"""Released vs fixed training (parent lookup + loss reduction) with five generation variants per checkpoint."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
import yaml

from higen_runner import HiGeN_Runner
from model_higen import Graph_Gen_MultiLevels, Edge_Link_Prediction
from utils.arg_helper import get_config, edict2dict
from utils.graph_helper import PMF_stat_HG
from utils.higen_data import HigenData
from utils.sbm_monitor import SBMEvaluator, MMDReference, graphs_from_files, isolated_evaluation, write_json
from utils.sbm_steps import GraphStream, Microbatches, apply_accumulated_update, checkpoint, restore, pack_numpy
from utils.wandb_logging import track_run

STOP = False
VARIANTS = {'released': dict(block=False, stop=False, ancestral=False),
            'block': dict(block=True, stop=False, ancestral=False),
            'stop': dict(block=False, stop=True, ancestral=False),
            'ancestral': dict(block=False, stop=False, ancestral=True),
            'all': dict(block=True, stop=True, ancestral=True)}
SPLITS = ('validation', 'overlap_validation', 'test')
METRIC_KEYS = ('degree', 'clustering', '4orbits', 'spectral')


def set_generation_flags(model, config, defaults, block, stop, ancestral):
    """Switch generation-only behaviour on a live model; `defaults` maps id(module)->(probe_mode, n_sample_best)."""
    config.model.fix_gen_prefix_block = block
    for module in model.modules():
        if isinstance(module, Edge_Link_Prediction):
            module.leaf_stop_inclusive = stop
            module.gen_sampler = 'ancestral' if ancestral else 'released'
            module._probe_mode, module._n_sample_best = (False, 1) if ancestral else defaults[id(module)]


def rng_state():
    return (random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())


def set_rng(value):
    random.setstate(value[0])
    np.random.set_state(value[1])
    torch.set_rng_state(value[2])
    torch.cuda.set_rng_state_all(value[3])


@contextmanager
def preserve_rng():
    value = rng_state()
    try:
        yield
    finally:
        set_rng(value)


def request_stop(*_):
    global STOP
    STOP = True


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def state_digest(model):
    h = hashlib.sha256()
    for name,value in model.state_dict().items():
        h.update(name.encode())
        if isinstance(value,(torch.nn.parameter.UninitializedParameter,torch.nn.parameter.UninitializedBuffer)):
            h.update(b'uninitialized')
        else:
            h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def randomness(dataset,stream):
    return digest({'python':random.getstate(),'numpy':pack_numpy(np.random.get_state()),
        'torch':torch.get_rng_state().tolist(),
        'cuda':[v.tolist() for v in torch.cuda.get_rng_state_all()],
        'dataset':pack_numpy(dataset.np_rand.get_state()),'stream':stream.state_dict()})


class FidelityEvaluator(SBMEvaluator):
    def __init__(self, config, runner, output, smoke):
        self.config, self.runner, self.output = config, runner, output
        self.sampling_seeds = (1234,) if smoke else (1234, 2345, 3456)
        self.generated_count, self.bootstrap = (2, 0) if smoke else (40, 0)
        self.loss_files = {'train': runner.file_names_train, 'validation': runner.file_names_dev}
        self.references = {'validation': MMDReference(graphs_from_files(runner.file_names_dev)),
                           'overlap_validation': MMDReference(graphs_from_files(runner.file_names_train[:40])),
                           'test': MMDReference(graphs_from_files(runner.file_names_test))}
        self.calibration = {}


def match(args,step,evidence):
    folder = args.output/'matching'
    write_json(folder/f'{args.arm}-{step:06d}.json',evidence)
    if args.no_peer:
        return
    other = 'fixed' if args.arm=='released' else 'released'
    peer = folder/f'{other}-{step:06d}.json'
    deadline = time.monotonic()+10800
    while not peer.exists():
        if STOP or time.monotonic()>deadline:
            raise RuntimeError('Peer synchronization stopped or timed out; checkpoints retained')
        time.sleep(1)
    theirs = json.loads(peer.read_text())
    assert theirs==evidence,('Matched-control invariant failed',step,theirs,evidence)
    print(f'MATCH_VERIFIED arm={args.arm} step={step}',flush=True)


def run(args):
    signal.signal(signal.SIGTERM,request_stop)
    signal.signal(signal.SIGINT,request_stop)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)
    directory = args.output/args.arm
    directory.mkdir(parents=True,exist_ok=True)
    if (directory/'complete.json').exists():
        print(f'ALREADY_COMPLETE {args.arm}',flush=True)
        return
    raw = yaml.safe_load(args.config.read_text())
    raw['seed'] = 1234
    raw['dataset'].update(data_path=str(args.data),max_num_nodes_all=201)
    raw['train'].update(batch_size=2,wd=0.,is_resume=False,max_epoch=20,
                        max_optimizer_steps=args.steps,gradient_accumulation_steps=1)
    raw['model']['mask_bipart_attention'] = True
    training_fix = args.arm == 'fixed'
    raw['model'].update(fix_parent_lookup=training_fix, fix_loss_reduction=training_fix,
                        fix_gen_prefix_block=False, leaf_stop_inclusive=False, gen_sampler='released')
    config_file = directory/'training.yaml'
    config_file.write_text(yaml.safe_dump(raw,sort_keys=False))
    config = get_config(str(config_file),exp_dir=str(directory/'runtime'),tag='training',gpu=0)
    config.use_amp,config.verbose = False,0
    runner = HiGeN_Runner(config)
    assert (runner.num_train,runner.num_dev,runner.num_test_gt)==(128,32,40)
    for tag in ('train','dev','test'):
        ordered = sorted(zip(getattr(runner,f'file_names_{tag}'),getattr(runner,f'graphs_{tag}')))
        setattr(runner,f'file_names_{tag}',[x[0] for x in ordered])
        setattr(runner,f'graphs_{tag}',[x[1] for x in ordered])
    runner.stat_HG_pmf = PMF_stat_HG(runner.graphs_train)
    runner.stat_HG_pmf.compute_stat_of_degree(runner.graphs_train)
    config.model.stat_HG_pmf = runner.stat_HG_pmf
    config.model.max_num_nodes = [6,201]
    assert config.gt.layers==8 and config.gt.dim_hidden==128 and config.model.num_mix_component==20
    assert config.train.lr==.0005 and config.train.optimizer=='Adam' and not config.train.lr_decay_epoch
    assert config.model.LP_model=='b10_m12_s1' and config.model.link_cntx_type=='cat72'
    assert config.dataset.holdout_validation and not config.dataset.is_overwrite_precompute
    hashes = {str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest()
              for p in runner.file_names_train+runner.file_names_dev}
    write_json(directory/'data_manifest.json',hashes)
    effective = edict2dict(config)
    effective.pop('logger',None)
    effective['model'].pop('stat_HG_pmf',None)
    effective.update(deterministic=True,arm=args.arm,torch_version=torch.__version__,
                     gpu=torch.cuda.get_device_name(),data_manifest_sha256=digest(hashes))
    write_json(directory/'effective_configuration.json',effective)
    if args.smoke:
        runner.file_names_train = runner.file_names_train[:4]
        runner.file_names_dev = runner.file_names_dev[:4]
        runner.file_names_test = runner.file_names_test[:4]
    dataset = HigenData(config,runner.file_names_train,len(runner.file_names_train))
    stream = GraphStream(len(dataset),1234)
    model = Graph_Gen_MultiLevels(config).to(config.device)
    optimizer = torch.optim.Adam(model.parameters(),lr=.0005,weight_decay=0.)
    warm = HigenData(config,runner.file_names_train,len(runner.file_names_train),tag='materialize')
    with torch.no_grad():
        model.eval()
        model(warm.to_device(warm.collate_fn([warm[0],warm[1]]),config.device))
    del warm
    defaults = {id(m): (m._probe_mode, m._n_sample_best) for m in model.modules() if isinstance(m, Edge_Link_Prediction)}
    assert defaults and all(v == (True, 100) for v in defaults.values()), defaults
    initial_digest = state_digest(model)
    state = {'optimizer_step':0,'initial_model_sha256':initial_digest,'run_id':None}
    latest = directory/'latest.json'
    if latest.exists():
        state = restore(json.loads(latest.read_text())['checkpoint'],model,optimizer,dataset,stream)
    evaluator = FidelityEvaluator(config,runner,args.output,args.smoke)
    # Evaluator construction must not alter the training RNG stream.
    # Seed the initial post-materialization stream explicitly and identically.
    if state['optimizer_step']==0:
        random.seed(1234)
        np.random.seed(1234)
        torch.manual_seed(1234)
    else:
        # restore again because constructing metric references can use library RNGs
        state = restore(json.loads(latest.read_text())['checkpoint'],model,optimizer,dataset,stream)
    if state['run_id'] is None:
        state['run_id'] = hashlib.sha256((str(args.output.resolve())+'/'+args.arm).encode()).hexdigest()[:8]
    def save():
        file = directory/f'step_{state["optimizer_step"]:09d}.pth'
        checkpoint(file,model,optimizer,state,dataset,stream)
        write_json(latest,{'checkpoint':str(file),'optimizer_step':state['optimizer_step'],'run_id':state['run_id']})
    save()
    match(args,state['optimizer_step'],{'initial_model_sha256':initial_digest,'data_sha256':digest(hashes),
          'rng_sha256':randomness(dataset,stream)})
    metadata = {'arm':args.arm,'fix_parent_lookup':training_fix,'fix_loss_reduction':training_fix,'seed':1234,'train_graphs':128,'batch_size':2,
                'learning_rate':.0005,'weight_decay':0.,'target_steps':args.steps,'deterministic':True}
    training_rng = rng_state()
    with track_run('train',directory,{**metadata,'smoke':args.smoke},
            step_metric='step',name=f'fidelity-{args.arm}-seed1234',group=args.group,
            run_id=state['run_id'],resume='allow') as tracking:
        if tracking is not None:
            write_json(directory/'wandb.json',{'url':tracking.url,'run_id':tracking.id})
        set_rng(training_rng)
        def log(values):
            with (directory/'history.jsonl').open('a') as f:
                f.write(json.dumps({'step':state['optimizer_step'],**values})+'\n')
            if tracking is not None and state['optimizer_step']>0:
                with preserve_rng():
                    tracking.log({'step':state['optimizer_step'],**values})
        def evaluate():
            step = state['optimizer_step']
            before = randomness(dataset,stream)
            results = {}
            try:
                for name,flags in VARIANTS.items():
                    set_generation_flags(model,config,defaults,**flags)
                    evaluation_dir = args.output/args.arm/name/'evaluations'/f'step_{step:09d}'
                    metrics_file = evaluation_dir/'metrics.json'
                    if metrics_file.exists() and (evaluation_dir/'generated_graphs.pickle.xz').exists():
                        saved_metrics = json.loads(metrics_file.read_text())
                        assert saved_metrics['optimizer_step']==step and saved_metrics['generated_per_seed']==evaluator.generated_count
                        values = saved_metrics['scalars']
                    else:
                        if evaluation_dir.exists():
                            evaluation_dir.rename(evaluation_dir.with_name(evaluation_dir.name+f'-partial-{time.time_ns()}'))
                        values,_ = evaluator.evaluate(model,step,f'{args.arm}/{name}')
                    results[name] = values
            finally:
                set_generation_flags(model,config,defaults,block=False,stop=False,ancestral=False)
            base = results['released']
            compact = {'loss/train_eval':base['train/eval_nll'],'loss/validation':base['validation/nll'],
                'loss/validation_coarse':base['validation/level_0/community_nll'],
                'loss/validation_leaf':base['validation/leaf_community_nll']+base['validation/leaf_bipart_nll']}
            for name,values in results.items():
                for split in SPLITS:
                    for metric in METRIC_KEYS:
                        compact[f'{name}/{split}/mmd_{metric}_x1000'] = values[f'{split}/mmd_{metric}_x1000']
            assert before==randomness(dataset,stream),'Evaluation changed training RNG state'
            log(compact)
            print(f'EVALUATED arm={args.arm} step={step} validation={compact["loss/validation"]:.6g}',flush=True)
        if state['optimizer_step'] in args.eval_steps:
            evaluate()  # resumed from a checkpoint saved at an evaluation step; finished variants are reloaded
        rolling = []
        while state['optimizer_step']<args.steps:
            model.train()
            loss,components,counts = apply_accumulated_update(model,optimizer,Microbatches(dataset,stream,1,2,config.device))
            state['optimizer_step'] += 1
            rolling.append(loss)
            step = state['optimizer_step']
            if step%64==0 or step==args.steps or STOP:
                save()
                log({'loss/train':float(np.mean(rolling))})
                rolling = []
                print(f'TRAIN arm={args.arm} step={step}',flush=True)
                if STOP:
                    if tracking is not None:
                        tracking.summary['stopped_at_step'] = step
                    raise SystemExit(130)
                match(args,step,{'initial_model_sha256':initial_digest,'data_sha256':digest(hashes),
                                'rng_sha256':randomness(dataset,stream)})
            if step in args.eval_steps:
                save()
                evaluate()
        save()
        if tracking is not None:
            tracking.summary['complete'] = True
        write_json(directory/'complete.json',{'step':state['optimizer_step'],'initial_model_sha256':initial_digest})
    runner.writer.close()
    print(f'COMPLETE arm={args.arm} steps={args.steps}',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm',choices=['released','fixed'],required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--config',type=Path,default=Path('configs/paper_candidate_SBM_higen.yaml'))
    parser.add_argument('--group',default='sbm-fidelity-flags-seed1234-20261116')
    parser.add_argument('--steps',type=int,default=4800)
    parser.add_argument('--eval-steps',type=int,nargs='+',default=[1200,2400,3600,4800])
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--no-peer',action='store_true')
    parsed = parser.parse_args()
    assert parsed.steps in parsed.eval_steps,'--steps must be one of --eval-steps'
    run(parsed)
