"""Prepare and execute the selected, step-matched SBM experiment suite."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def verify_data(root):
    import pickle
    manifest = json.loads((root/'manifest.json').read_text())
    identities = {}
    for collection,split,count in [('small','train',128),('small','dev',32),('small','test',40),
                                   ('large','train',1280),('large','dev',32),('large','test',40)]:
        files = list((root/collection/'SBM'/f'model_higen_{split}_BFSDC_precompute').glob('*.p'))
        assert len(files)==count,(collection,split,len(files))
        values = []
        for file in files:
            with file.open('rb') as handle:
                values.append(pickle.load(handle)[0].leaf_graph().id)
        assert len(set(values))==count
        identities[f'{collection}/{split}'] = set(values)
    audit = set()
    for file in (root/'audit_validation').glob('*.p'):
        with file.open('rb') as handle:
            audit.add(pickle.load(handle)[0].leaf_graph().id)
    assert len(audit)==512
    assert identities['small/train']<=identities['large/train']
    assert identities['small/dev']==identities['large/dev']
    assert identities['small/test']==identities['large/test']
    groups = [identities['large/train'],identities['small/dev'],identities['small/test'],audit]
    assert all(not groups[a]&groups[b] for a in range(4) for b in range(a+1,4))
    for source, expected in manifest['source_hashes'].items():
        path = Path(source)
        if path.suffix!='.p':
            continue
        for collection in ('small','large'):
            copy = root/collection/'SBM'/path.parent.name/path.name
            assert hashlib.sha256(copy.read_bytes()).hexdigest()==expected
    for row in manifest['new_graphs']:
        assert hashlib.sha256(Path(row['cache']).read_bytes()).hexdigest()==row['sha256']
    return manifest


def prepare(args):
    args.output.mkdir(parents=True,exist_ok=False)
    manifest = verify_data(args.data_root)
    budget = args.base_epochs*64
    configurations = [('R1',128,0.,1,'small',[('R1',budget)]),
        ('R2',128,1e-4,1,'small',[('R2',budget)]),
        ('R3',64,0.,1,'small',[('R3',budget)]),
        ('R4',64,1e-4,1,'small',[('R4',budget)]),
        ('R5_R9',128,0.,1,'large',[('R5',budget),('R9',10*budget)]),
        ('R10',128,0.,10,'large',[('R10',budget)])]
    jobs = {}
    source = json.loads(Path('source_manifest.json').read_text()) if Path('source_manifest.json').exists() else {}
    for name,width,wd,accumulation,data,phases in configurations:
        specification = {'worker':name,'suite':args.suite+('-smoke' if args.smoke else ''),
            'data_root':str(args.data_root.resolve()),'train_root':str((args.data_root/data).resolve()),
            'data_manifest_sha256':hashlib.sha256((args.data_root/'manifest.json').read_bytes()).hexdigest(),
            'source_archive_sha256':source.get('archive_sha256'),
            'source_archive':str(Path('source_bundle.tar.gz').resolve()),
            'source_manifest':str(Path('source_manifest.json').resolve()),
            'width':width,'weight_decay':wd,'accumulation':accumulation,'seed':1234,
            'physical_batch_size':2,'base_epochs':args.base_epochs,'S':budget,
            'evaluate_every_steps':2 if args.smoke else budget//20,
            'early_evaluation_steps':[1] if args.smoke else [64,320,1280],
            'log_every_steps':1 if args.smoke else 64,
            'phases':[{'id':phase,'target_steps':(index+1 if name=='R5_R9' else 2) if args.smoke else steps}
                      for index,(phase,steps) in enumerate(phases)],
            'output':str((args.output/name).resolve()),'smoke':args.smoke,
            'common_node_embedding_input_dim':manifest['common_node_embedding_input_dim'],
            'common_generation_caps':manifest['common_generation_caps']}
        path = args.output/'specifications'/f'{name}.json'
        write_json(path,specification)
        jobs[name] = str(path.resolve())
    queue = ['R1','R5_R9','R10','R2','R3','R4'] if not args.smoke else ['R1','R5_R9','R10','R3']
    plan = {'suite':args.suite,'smoke':args.smoke,'max_parallel':3,'queue':queue,'jobs':jobs,
            'base_epochs':args.base_epochs,'S':budget,'selected_logical_runs':['R1','R2','R3','R4','R5','R9','R10'],
            'dataset_verified':True,'queue_reason':'Start both long data-exposure controls early; regularization variants use freed slots.'}
    write_json(args.output/'plan.json',plan)
    print(json.dumps(plan),flush=True)


def worker(args):
    import random
    import numpy as np
    import torch
    import yaml
    from higen_runner import HiGeN_Runner
    from utils.arg_helper import get_config
    from utils.sbm_steps import train_suite_worker
    specification = json.loads(args.specification.read_text())
    output = Path(specification['output'])
    output.mkdir(parents=True,exist_ok=True)
    raw = yaml.safe_load(Path('configs/paper_candidate_SBM_higen.yaml').read_text())
    raw['dataset']['data_path'] = specification['train_root']
    raw['dataset']['max_num_nodes_all'] = specification['common_node_embedding_input_dim']
    for name in ('hidden_dim','embedding_dim','hidden_dim_gps'):
        raw['model'][name] = specification['width']
    raw['model']['mask_bipart_attention'] = True
    training_count = 128 if specification['worker'] in ('R1','R2','R3','R4') else 1280
    total_steps = specification['phases'][-1]['target_steps']
    raw['train'].update(batch_size=2,wd=specification['weight_decay'],is_resume=False,
        max_epoch=max(1,int(np.ceil(total_steps*2*specification['accumulation']/training_count))),
        max_optimizer_steps=total_steps,gradient_accumulation_steps=specification['accumulation'],
        validation_optimizer_steps=specification['evaluate_every_steps'])
    raw['seed'] = specification['seed']
    path = output/'training.yaml'
    path.write_text(yaml.safe_dump(raw,sort_keys=False))
    config = get_config(str(path),exp_dir=str(output/'runtime'),tag='training',gpu=0)
    config.use_amp = False
    config.verbose = 0
    assert config.gt.layer_type=='CustomGatedGCN+BiasedTransformer'
    assert config.gt.dim_hidden==config.gt.dim_inner==config.model.hidden_dim==specification['width']
    assert config.train.optimizer=='Adam' and config.train.lr==.0005 and not config.train.lr_decay_epoch
    assert config.dataset.holdout_validation and not config.dataset.is_overwrite_precompute
    torch.set_num_threads(2)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    runner = HiGeN_Runner(config)
    expected = 128 if specification['worker'] in ('R1','R2','R3','R4') else 1280
    assert (runner.num_train,runner.num_dev,runner.num_test_gt)==(expected,32,40)
    manifest = json.loads(Path(specification['data_root']).joinpath('manifest.json').read_text())
    resume = None
    if args.resume and (output/'latest.json').exists():
        resume = json.loads((output/'latest.json').read_text())['checkpoint']
    write_json(output/'effective_configuration.json',{
        **specification,'optimizer':'Adam','learning_rate':.0005,'attention':config.gt.layer_type,
        'gps_layers':config.gt.layers,'gps_width':config.gt.dim_hidden,'mixtures':config.model.num_mix_component,
        'split_sizes':[expected,32,40],'audit_validation_size':512,'amp':False,'resume_checkpoint':resume})
    train_suite_worker(config,runner,specification,output,manifest,smoke=specification['smoke'],resume=resume)


def launch(args):
    plan = json.loads(args.plan.read_text())
    output = args.plan.parent
    active, complete, failed, logs = {},[],[],{}
    pending = list(plan['queue'])
    state_path = output/'queue_state.json'
    if state_path.exists():
        old = json.loads(state_path.read_text())
        complete = old.get('complete',[])
        pending = [name for name in plan['queue'] if name not in complete]
    try:
        while pending or active:
            while pending and len(active)<plan['max_parallel']:
                name = pending.pop(0)
                directory = Path(json.loads(Path(plan['jobs'][name]).read_text())['output'])
                if (directory/'complete.json').exists():
                    complete.append(name)
                    continue
                handle = (output/f'{name}-process.log').open('a')
                logs[name] = handle
                command = [sys.executable,'-u',__file__,'worker','--specification',plan['jobs'][name],'--resume']
                active[name] = subprocess.Popen(command,stdout=handle,stderr=subprocess.STDOUT)
            for name,process in list(active.items()):
                code = process.poll()
                if code is not None:
                    (complete if code==0 else failed).append(name)
                    logs.pop(name).close()
                    del active[name]
            write_json(state_path,{'active':{name:process.pid for name,process in active.items()},
                'pending':pending,'complete':complete,'failed':failed,'updated_unix':time.time()})
            if failed and plan['smoke']:
                raise RuntimeError(f'Suite smoke check failed: {failed}')
            if active:
                time.sleep(5)
        if failed:
            raise RuntimeError(f'Suite workers failed: {failed}; successful outputs preserved')
        print('SUITE_SMOKE_COMPLETE' if plan['smoke'] else 'SUITE_COMPLETE',flush=True)
    finally:
        for process in active.values():
            if process.poll() is None:
                process.terminate()
        for process in active.values():
            process.wait()
        for handle in logs.values():
            handle.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('prepare','worker','launch'))
    parser.add_argument('--data-root',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--base-epochs',type=int,default=1500)
    parser.add_argument('--suite',default='sbm-scaling-regularization-20261108')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--specification',type=Path)
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    {'prepare':prepare,'worker':worker,'launch':launch}[args.mode](args)


if __name__ == '__main__':
    main()
