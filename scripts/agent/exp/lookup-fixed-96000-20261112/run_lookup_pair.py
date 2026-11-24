"""Isolated original/corrected parent-lookup training; never edits production modules."""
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

ORIGINAL = Edge_Link_Prediction.get_parent_context_of_node
STOP = False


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


@contextmanager
def policy(corrected):
    def fixed(self,g_batch,parent_graph):
        result = ORIGINAL(self,g_batch,parent_graph)
        parent_ids = g_batch.parent_node_id[g_batch.ptr[:-1]]
        context = torch.stack([g_batch.remaining_weight,g_batch.all_weight,g_batch.num_nodes_aug_graph],dim=1)
        return (*result[:3],torch.cat([parent_graph.x[parent_ids,:],context],dim=1))
    Edge_Link_Prediction.get_parent_context_of_node = fixed if corrected else ORIGINAL
    try:
        yield
    finally:
        Edge_Link_Prediction.get_parent_context_of_node = ORIGINAL


class PairEvaluator(SBMEvaluator):
    def __init__(self,config,runner,output,smoke):
        self.config,self.runner,self.output = config,runner,output
        self.sampling_seeds = (1234,) if smoke else (1234,2345,3456)
        self.generated_count,self.bootstrap = (2,8) if smoke else (32,200)
        self.loss_files = {'train':runner.file_names_train,'validation':runner.file_names_dev}
        self.references = {'validation':MMDReference(graphs_from_files(runner.file_names_dev))}
        self.calibration = {}


def match(args,step,evidence):
    folder = args.output/'matching'
    write_json(folder/f'{args.arm}-{step:06d}.json',evidence)
    if args.no_peer:
        return
    other = 'corrected' if args.arm=='original' else 'original'
    peer = folder/f'{other}-{step:06d}.json'
    deadline = time.monotonic()+900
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
    if (directory/'complete.json').exists() and json.loads((directory/'complete.json').read_text())['step']>=args.steps:
        print(f'ALREADY_COMPLETE {args.arm}',flush=True)
        return
    raw = yaml.safe_load(args.config.read_text())
    raw['seed'] = 1234
    raw['dataset'].update(data_path=str(args.data),max_num_nodes_all=201)
    raw['train'].update(batch_size=2,wd=0.,is_resume=False,max_epoch=(args.steps+63)//64,
                        max_optimizer_steps=args.steps,gradient_accumulation_steps=1)
    raw['model']['mask_bipart_attention'] = True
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
    effective.update(deterministic=True,lookup=args.arm,torch_version=torch.__version__,
                     gpu=torch.cuda.get_device_name(),data_manifest_sha256=digest(hashes))
    write_json(directory/'effective_configuration.json',effective)
    if args.smoke:
        runner.file_names_train = runner.file_names_train[:4]
        runner.file_names_dev = runner.file_names_dev[:4]
    dataset = HigenData(config,runner.file_names_train,len(runner.file_names_train))
    stream = GraphStream(len(dataset),1234)
    model = Graph_Gen_MultiLevels(config).to(config.device)
    optimizer = torch.optim.Adam(model.parameters(),lr=.0005,weight_decay=0.)
    warm = HigenData(config,runner.file_names_train,len(runner.file_names_train),tag='materialize')
    with torch.no_grad():
        model.eval()
        model(warm.to_device(warm.collate_fn([warm[0],warm[1]]),config.device))
    del warm
    initial_digest = state_digest(model)
    state = {'optimizer_step':0,'initial_model_sha256':initial_digest,'run_id':None}
    latest = directory/'latest.json'
    if latest.exists():
        state = restore(json.loads(latest.read_text())['checkpoint'],model,optimizer,dataset,stream)
    evaluator = PairEvaluator(config,runner,args.output,args.smoke)
    # Evaluator construction must not alter the training RNG stream.
    # Seed the initial post-materialization stream explicitly and identically.
    if state['optimizer_step']==0:
        random.seed(1234)
        np.random.seed(1234)
        torch.manual_seed(1234)
    else:
        # restore again because constructing metric references can use library RNGs
        state = restore(json.loads(latest.read_text())['checkpoint'],model,optimizer,dataset,stream)
    assert latest.exists(), 'Continuation requires a checkpoint'
    assert args.arm=='corrected' and args.no_peer
    assert state['optimizer_step']>=4800
    assert state['run_id']=={'original':'8d7d589a','corrected':'b87fa696'}[args.arm]
    initial_digest = state['initial_model_sha256']
    checkpoint_path = Path(json.loads(latest.read_text())['checkpoint'])
    with torch.serialization.safe_globals([torch.nn.parameter.UninitializedParameter,torch.nn.parameter.UninitializedBuffer]):
        payload = torch.load(checkpoint_path,map_location='cpu',weights_only=True)
    def equal(a,b):
        if isinstance(a,(torch.nn.parameter.UninitializedParameter,torch.nn.parameter.UninitializedBuffer)):
            return type(a)==type(b)
        if isinstance(a,torch.Tensor):
            return torch.equal(a.cpu(),b.cpu())
        if isinstance(a,dict):
            return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
        if isinstance(a,(list,tuple)):
            return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
        return a==b
    assert equal(payload['model'],model.state_dict()), 'Model restore mismatch'
    assert equal(payload['optimizer'],optimizer.state_dict()), 'Optimizer restore mismatch'
    expected_rng=digest({'python':payload['python_rng'],'numpy':payload['numpy_rng'],
        'torch':payload['torch_rng'].tolist(),'cuda':[v.tolist() for v in payload['cuda_rng']],
        'dataset':payload['dataset_rng'],'stream':payload['stream']})
    assert expected_rng==randomness(dataset,stream), 'RNG restore mismatch'
    if state['optimizer_step']==4800:
        old=json.loads((args.output/'baseline_matching'/f'{args.arm}-004800.json').read_text())
        assert old=={'initial_model_sha256':initial_digest,'data_sha256':digest(hashes),'rng_sha256':expected_rng}
    write_json(directory/f'resume_verified_{state["optimizer_step"]:06d}.json',
        {'step':state['optimizer_step'],'run_id':state['run_id'],'model_optimizer_rng_exact':True,
         'checkpoint_sha256':hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),'rng_sha256':expected_rng})
    del payload
    def save():
        file = directory/(f'step_{state["optimizer_step"]:09d}.pth' if state['optimizer_step']%3200==0 or state['optimizer_step']==args.steps else 'resume_latest.pth')
        checkpoint(file,model,optimizer,state,dataset,stream)
        write_json(latest,{'checkpoint':str(file),'optimizer_step':state['optimizer_step'],'run_id':state['run_id']})
    match(args,state['optimizer_step'],{'initial_model_sha256':initial_digest,'data_sha256':digest(hashes),
          'rng_sha256':randomness(dataset,stream)})
    metadata = {'lookup':args.arm,'seed':1234,'train_graphs':128,'batch_size':2,
                'learning_rate':.0005,'weight_decay':0.,'target_steps':args.steps,'deterministic':True}
    training_rng = rng_state()
    with policy(args.arm=='corrected'),track_run('train',directory,{'smoke':args.smoke},
            step_metric='step',name=f'lookup-{args.arm}-seed1234',group=args.group,
            run_id=state['run_id'],resume='must') as tracking:
        if tracking is not None:
            assert tracking.id==state['run_id'] and tracking.resumed
            tracking.config.update(metadata,allow_val_change=True)
            tracking.summary['complete'] = False
            write_json(directory/'wandb.json',{'url':tracking.url,'run_id':tracking.id})
        set_rng(training_rng)
        def log(values):
            with (directory/'history.jsonl').open('a') as f:
                f.write(json.dumps({'step':state['optimizer_step'],**values})+'\n')
            if tracking is not None and state['optimizer_step']>0:
                with preserve_rng():
                    tracking.log({'step':state['optimizer_step'],**values})
        def evaluate(full=False):
            step = state['optimizer_step']
            before = randomness(dataset,stream)
            if full:
                evaluation_dir = directory/'evaluations'/f'step_{step:09d}'
                metrics_file = evaluation_dir/'metrics.json'
                if metrics_file.exists() and (evaluation_dir/'generated_graphs.pickle.xz').exists():
                    saved_metrics = json.loads(metrics_file.read_text())
                    assert saved_metrics['optimizer_step']==step and saved_metrics['generated_per_seed']==evaluator.generated_count
                    values,record = saved_metrics['scalars'],str(metrics_file)
                else:
                    if evaluation_dir.exists():
                        evaluation_dir.rename(evaluation_dir.with_name(evaluation_dir.name+f'-partial-{time.time_ns()}'))
                    values,record = evaluator.evaluate(model,step,args.arm)
                compact = {'loss/train_eval':values['train/eval_nll'],'loss/validation':values['validation/nll'],
                    'loss/validation_coarse':values['validation/level_0/community_nll'],
                    'loss/validation_leaf':values['validation/leaf_community_nll']+values['validation/leaf_bipart_nll'],
                    **{f'mmd/{short}_x1000':values[f'validation/mmd_{key}_x1000']
                       for short,key in [('degree','degree'),('clustering','clustering'),('orbits','4orbits'),('spectral','spectral')]}}
            else:
                with isolated_evaluation(model):
                    values,records = evaluator.losses(model,runner.file_names_dev,'validation')
                write_json(directory/f'validation_{step:06d}.json',{'scalars':values,'per_graph':records})
                compact = {'loss/validation':values['nll'],'loss/validation_coarse':values['level_0/community_nll'],
                           'loss/validation_leaf':values['leaf_community_nll']+values['leaf_bipart_nll']}
            assert before==randomness(dataset,stream),'Evaluation changed training RNG state'
            if full and tracking is not None:
                with preserve_rng():
                    for path in evaluation_dir.iterdir():
                        if path.is_file():
                            tracking.save(str(path.resolve()),base_path=str(directory.resolve()),policy='now')
            if step>0:
                log(compact)
            print(f'EVALUATED arm={args.arm} step={step} validation={compact["loss/validation"]:.6g} logged={step>0}',flush=True)
        if state['optimizer_step']>4800 and state['optimizer_step']%3200==0 and state['optimizer_step']<args.steps:
            evaluate(full=True)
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
            if step%3200==0 and step<args.steps:
                evaluate(full=True)
        evaluate(full=True)
        save()
        if tracking is not None:
            for path in list(directory.glob('validation_*.json'))+list((directory/'evaluations').rglob('*')):
                if path.is_file():
                    tracking.save(str(path.resolve()),base_path=str(directory.resolve()),policy='now')
            tracking.summary['complete'] = True
        write_json(directory/'complete.json',{'step':state['optimizer_step'],'initial_model_sha256':initial_digest})
    runner.writer.close()
    print(f'COMPLETE arm={args.arm} steps={args.steps}',flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm',choices=['original','corrected'],required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--config',type=Path,default=Path('configs/paper_candidate_SBM_higen.yaml'))
    parser.add_argument('--group',default='sbm-lookup-pair-seed1234-20261111')
    parser.add_argument('--steps',type=int,default=1280)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--no-peer',action='store_true')
    run(parser.parse_args())
