import argparse,copy,hashlib,json,math,os,signal,time
from pathlib import Path
import numpy as np
import torch
import yaml
from higen_runner import HiGeN_Runner
from model_higen import Graph_Gen_MultiLevels
from utils.arg_helper import get_config,edict2dict
from utils.graph_helper import PMF_stat_HG
from utils.higen_data import HigenData
from utils.sbm_monitor import write_json,isolated_evaluation
from utils.sbm_steps import GraphStream,Microbatches,apply_accumulated_update,checkpoint,restore
from utils.wandb_logging import track_run
from run_lookup_pair import policy,PairEvaluator,randomness,state_digest,digest,rng_state,set_rng,preserve_rng
from mixture_intervention import MixtureMonitor,unchanged_state,input_digest,synthetic_checks

STOP=False
def stop(*_):
    global STOP
    STOP=True
def equal(a,b):
    if isinstance(a,(torch.nn.parameter.UninitializedParameter,torch.nn.parameter.UninitializedBuffer)):return type(a)==type(b)
    if isinstance(a,torch.Tensor):return torch.equal(a.detach().cpu(),b.detach().cpu())
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b
def load_payload(path):
    with torch.serialization.safe_globals([torch.nn.parameter.UninitializedParameter,torch.nn.parameter.UninitializedBuffer]):
        return torch.load(path,map_location='cpu',weights_only=True)

def main(args):
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    start,target=4800,5120
    assert args.case=='recovery'
    coefficient=.01
    entropy_coefficient=0. if args.arm=='control' else .01
    case_root=Path.cwd()/'results'/args.case;directory=case_root/args.arm
    directory.mkdir(parents=True,exist_ok=True)
    if (directory/'complete.json').exists():return
    raw=yaml.safe_load(Path('configs/paper_candidate_SBM_higen.yaml').read_text())
    raw['seed']=1234;raw['dataset'].update(data_path='/home/zhuraa/projects/GDL-HiGen/data/scaling-v1/small',max_num_nodes_all=201)
    raw['train'].update(batch_size=2,wd=0.,is_resume=False,max_epoch=target//64,max_optimizer_steps=target,gradient_accumulation_steps=1)
    raw['model']['mask_bipart_attention']=True
    cfgfile=directory/'training.yaml';cfgfile.write_text(yaml.safe_dump(raw))
    config=get_config(str(cfgfile),exp_dir=str(directory/'runtime'),tag='training',gpu=0)
    config.use_amp,config.verbose=False,0
    runner=HiGeN_Runner(config)
    assert (runner.num_train,runner.num_dev,runner.num_test_gt)==(128,32,40)
    for tag in ('train','dev','test'):
        ordered=sorted(zip(getattr(runner,'file_names_'+tag),getattr(runner,'graphs_'+tag)))
        setattr(runner,'file_names_'+tag,[x[0] for x in ordered]);setattr(runner,'graphs_'+tag,[x[1] for x in ordered])
    runner.stat_HG_pmf=PMF_stat_HG(runner.graphs_train);runner.stat_HG_pmf.compute_stat_of_degree(runner.graphs_train)
    config.model.stat_HG_pmf=runner.stat_HG_pmf;config.model.max_num_nodes=[6,201]
    assert config.gt.layers==8 and config.gt.dim_hidden==128 and config.model.num_mix_component==20
    assert config.train.lr==.0005 and config.train.optimizer=='Adam' and not config.train.lr_decay_epoch
    assert config.model.LP_model=='b10_m12_s1' and config.model.link_cntx_type=='cat72'
    assert config.dataset.holdout_validation and not config.dataset.is_overwrite_precompute
    hashes={str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in runner.file_names_train+runner.file_names_dev}
    write_json(directory/'data_manifest.json',hashes)
    effective=edict2dict(config);effective.pop('logger',None);effective['model'].pop('stat_HG_pmf',None)
    effective.update(lookup='corrected',usage_lambda=coefficient,entropy_beta=entropy_coefficient,case=args.case,gpu=torch.cuda.get_device_name(),deterministic=True)
    write_json(directory/'effective_configuration.json',effective)
    dataset=HigenData(config,runner.file_names_train,128);stream=GraphStream(128,1234)
    model=Graph_Gen_MultiLevels(config).to(config.device)
    optimizer=torch.optim.Adam(model.parameters(),lr=.0005,weight_decay=0.)
    warm=HigenData(config,runner.file_names_train,128)
    with torch.no_grad():
        model.eval();model(warm.to_device(warm.collate_fn([warm[0],warm[1]]),config.device))
    del warm
    evaluator=PairEvaluator(config,runner,case_root,False)
    latest=directory/'latest.json'
    source=Path(json.loads(latest.read_text())['checkpoint']) if latest.exists() else Path.cwd()/'starts'/f'{args.case}.pth'
    state=restore(source,model,optimizer,dataset,stream)
    payload=load_payload(source)
    assert equal(payload['model'],model.state_dict()) and equal(payload['optimizer'],optimizer.state_dict())
    expected=digest({'python':payload['python_rng'],'numpy':payload['numpy_rng'],'torch':payload['torch_rng'].tolist(),
        'cuda':[v.tolist() for v in payload['cuda_rng']],'dataset':payload['dataset_rng'],'stream':payload['stream']})
    assert expected==randomness(dataset,stream)
    if not latest.exists():
        assert state['optimizer_step']==start
        historical=json.loads((Path.cwd()/'starts'/f'{args.case}-matching.json').read_text())
        assert historical['data']==digest(hashes) and historical['rng']==expected
        assert historical['input_chain']==state['input_chain']
        assert state['run_id']=='f920fd38' and state['optimizer_step']==4800
        state.update(parent_run_id=state['run_id'],run_id=hashlib.sha256(f'entropy-control-20261113/{args.case}/{args.arm}'.encode()).hexdigest()[:8],
                     input_chain='start',start_model_sha256=state_digest(model),case=args.case,arm=args.arm,usage_lambda=coefficient,entropy_beta=entropy_coefficient)
    assert state['case']==args.case and state['arm']==args.arm and state['usage_lambda']==coefficient and state['entropy_beta']==entropy_coefficient
    write_json(directory/f'restore_verified_{state["optimizer_step"]:06d}.json',{'model_optimizer_rng_exact':True,'step':state['optimizer_step'],
        'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'run_id':state['run_id'],'parent_run_id':state['parent_run_id']})
    del payload
    ids=[id(p) for group in optimizer.param_groups for p in group['params']]
    assert len(ids)==len(set(ids))
    def match():
        step=state['optimizer_step'];folder=case_root/'matching'
        evidence={'initial_state':state['start_model_sha256'],'data':digest(hashes),'rng':randomness(dataset,stream),'input_chain':state['input_chain']}
        write_json(folder/f'{args.arm}-{step:06d}.json',evidence)
        peer=folder/f'{"penalty" if args.arm=="control" else "control"}-{step:06d}.json';deadline=time.monotonic()+1200
        while not peer.exists():
            if STOP or time.monotonic()>deadline:raise RuntimeError('Peer barrier interrupted')
            time.sleep(1)
        assert json.loads(peer.read_text())==evidence,('Paired controls differ',step)
        print('MATCH_VERIFIED',args.case,args.arm,step,flush=True)
    def save():
        path=directory/f'step_{state["optimizer_step"]:09d}.pth'
        checkpoint(path,model,optimizer,state,dataset,stream)
        write_json(latest,{'checkpoint':str(path),'optimizer_step':state['optimizer_step'],'run_id':state['run_id']})
    def next_batch():return next(iter(Microbatches(dataset,stream,1,2,config.device)))
    monitor=MixtureMonitor(model,coefficient,entropy_coefficient)
    for p in monitor.head_parameters():assert ids.count(id(p))==1
    def preflight():
        parameters=[p for p in model.parameters() if p.requires_grad and not isinstance(p,torch.nn.parameter.UninitializedParameter)]
        results=[]
        for enabled in (False,True):
            with unchanged_state(model,dataset,stream):
                monitor.enabled=enabled;old_coefficient=monitor.coefficient;monitor.coefficient=0
                old_entropy=monitor.entropy_coefficient;monitor.entropy_coefficient=0
                model.train();batch=next_batch();target_hash=input_digest(batch)
                loss=model(batch)
                gradients=torch.autograd.grad(loss,parameters,allow_unused=True)
                results.append((float(loss.detach()),target_hash,[g.detach().cpu() if g is not None else None for g in gradients]))
                if enabled:mask_error=monitor.check_masked_bce()
                monitor.coefficient=old_coefficient;monitor.entropy_coefficient=old_entropy;monitor.release()
        monitor.enabled=True
        assert results[0][0]==results[1][0] and results[0][1]==results[1][1]
        max_error=0.
        for a,b in zip(results[0][2],results[1][2]):
            if a is None or b is None:assert a is b
            else:
                assert torch.isfinite(a).all() and torch.isfinite(b).all()
                torch.testing.assert_close(a,b,rtol=0,atol=0)
                max_error=max(max_error,float((a-b).abs().max()))
        write_json(directory/'preflight.json',{'lambda_zero_loss_exact':True,'lambda_zero_all_parameter_gradients_exact':True,
            'gradient_max_error':max_error,'mask_bce_max_error':mask_error,'synthetic':synthetic_checks()})
    def probe():
        before=randomness(dataset,stream);before_model=state_digest(model)
        with unchanged_state(model,dataset,stream):
            model.train();batch=next_batch();h=input_digest(batch);model(batch)
            result={**monitor.stats(),'gradients':monitor.gradients(),'input_sha256':h,'step':state['optimizer_step']}
            monitor.release()
        assert before==randomness(dataset,stream) and before_model==state_digest(model)
        write_json(directory/'diagnostics'/f'gradient_{state["optimizer_step"]:06d}.json',result)
    def validation_diagnostics():
        rows=[]
        with unchanged_state(model,dataset,stream),isolated_evaluation(model):
            import random
            random.seed(1234);np.random.seed(1234);torch.manual_seed(1234)
            ds=HigenData(config,runner.file_names_dev,32,tag='validation')
            for i in range(32):
                model(ds.to_device(ds.collate_fn([ds[i]]),config.device))
                rows.append({'file':str(runner.file_names_dev[i]),**monitor.stats()});monitor.release()
        prior=np.mean([r['prior_usage'] for r in rows],axis=0);posterior=np.mean([r['posterior_usage'] for r in rows],axis=0)
        ent=lambda p:float(np.exp(-np.sum(p*np.log(np.maximum(p,1e-300)))))
        result={'step':state['optimizer_step'],'prior_usage':prior.tolist(),'posterior_usage':posterior.tolist(),
            'prior_effective':ent(prior),'posterior_effective':ent(posterior),'prior_max':float(prior.max()),'posterior_max':float(posterior.max()),
            'leaf_nll':float(np.mean([r['leaf_nll'] for r in rows])),
            'normalized_entropy':float(np.mean([r['normalized_entropy'] for r in rows])),
            'confident_wrong_99':float(np.mean([r['confident_wrong_99'] for r in rows])),
            'component_probability_rms_difference':float(np.mean([r['component_probability_rms_difference'] for r in rows])), 'per_graph':rows}
        write_json(directory/'diagnostics'/f'validation_{state["optimizer_step"]:06d}.json',result)
        return result
    with policy(True):
        before=randomness(dataset,stream);before_model=state_digest(model);preflight();assert before==randomness(dataset,stream)
        assert before_model==state_digest(model),'Preflight changed model state'
        save();match()
        metadata={'case':args.case,'treatment':args.arm,'usage_lambda':coefficient,'entropy_beta':entropy_coefficient,'seed':1234,'batch_size':2,'learning_rate':.0005,
            'start_step':start,'target_steps':target,'parent_run_id':state['parent_run_id']}
        training_rng=rng_state()
        with track_run('train',directory,metadata,step_metric='step',name=f'entropy-{args.arm}',
                       group='entropy-control-20261113',run_id=state['run_id'],resume='must' if (directory/'wandb.json').exists() else 'never') as tracking:
            assert tracking is not None and tracking.id==state['run_id']
            write_json(directory/'wandb.json',{'url':tracking.url,'run_id':tracking.id});set_rng(training_rng)
            def log(values):
                row={'step':state['optimizer_step'],**values}
                with (directory/'history.jsonl').open('a') as h:h.write(json.dumps(row)+'\n')
                if state['optimizer_step']>0:
                    with preserve_rng():tracking.log(row)
            def evaluate(full=False):
                before=randomness(dataset,stream);step=state['optimizer_step']
                if full:
                    eval_dir=directory/'evaluations'/f'step_{step:09d}'
                    if (eval_dir/'metrics.json').exists():
                        values=json.loads((eval_dir/'metrics.json').read_text())['scalars']
                    else:
                        if eval_dir.exists():eval_dir.rename(eval_dir.with_name(eval_dir.name+f'.interrupted-{time.time_ns()}'))
                        values,_=evaluator.evaluate(model,step,args.arm)
                    values={'loss/train_eval':values['train/eval_nll'],'loss/validation':values['validation/nll'],
                        'loss/validation_coarse':values['validation/level_0/community_nll'],
                        'loss/validation_leaf':values['validation/leaf_community_nll']+values['validation/leaf_bipart_nll'],
                        **{f'mmd/{short}_x1000':values[f'validation/mmd_{key}_x1000'] for short,key in
                        [('degree','degree'),('clustering','clustering'),('orbits','4orbits'),('spectral','spectral')]}}
                else:
                    with isolated_evaluation(model):v,records=evaluator.losses(model,runner.file_names_dev,'validation')
                    write_json(directory/f'validation_{step:06d}.json',{'scalars':v,'per_graph':records})
                    values={'loss/validation':v['nll'],'loss/validation_coarse':v['level_0/community_nll'],
                            'loss/validation_leaf':v['leaf_community_nll']+v['leaf_bipart_nll']}
                monitor.release();stats=validation_diagnostics()
                values.update({'mixture/validation_entropy':stats['normalized_entropy'],'mixture/validation_effective':stats['posterior_effective'],'mixture/validation_confident_wrong':stats['confident_wrong_99']})
                assert before==randomness(dataset,stream),'Evaluation altered training RNG'
                log(values);print('EVALUATED',args.case,args.arm,step,values['loss/validation'],stats['posterior_effective'],flush=True)
            probe();evaluate()
            probe_steps={start+i for i in (1,8,32,64,128,320,640,1280,2560,4800) if start+i<=target}
            eval_steps={start+i for i in (64,128,320) if start+i<target}
            if args.case=='scratch':eval_steps.update((640,1280,2560,3840))
            rolling=[];rolling_kl=[];rolling_entropy=[]
            class Batches:
                count=1
                def __iter__(self):
                    batch=next_batch();state['input_chain']=hashlib.sha256((state['input_chain']+input_digest(batch)).encode()).hexdigest()
                    yield batch
            while state['optimizer_step']<target:
                model.train();loss,components,_=apply_accumulated_update(model,optimizer,Batches())
                assert math.isfinite(loss)
                rolling_entropy.append(components['normalized_entropy']);rolling.append(components['objective_unregularized']);rolling_kl.append(components['usage_kl']);monitor.release()
                state['optimizer_step']+=1;step=state['optimizer_step']
                if step%64==0 or STOP:
                    save();log({'loss/train':float(np.mean(rolling)),'mixture/train_usage_kl':float(np.mean(rolling_kl)),'mixture/train_entropy':float(np.mean(rolling_entropy))})
                    rolling.clear();rolling_kl.clear();rolling_entropy.clear()
                    if STOP:raise SystemExit(130)
                    match();print('TRAIN',args.case,args.arm,step,flush=True)
                if step in probe_steps:probe()
                if step in eval_steps:evaluate()
            evaluate(full=True);save()
            with preserve_rng():
                for path in list(directory.glob('validation_*.json'))+list((directory/'diagnostics').glob('*.json'))+list((directory/'evaluations').rglob('*')):
                    if path.is_file():tracking.save(str(path.resolve()),base_path=str(directory.resolve()),policy='now')
                tracking.summary['complete']=True
            write_json(directory/'complete.json',{'step':target,'run_id':state['run_id']})
        runner.writer.close();print('COMPLETE',args.case,args.arm,target,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--case',choices=['scratch','recovery'],required=True)
    parser.add_argument('--arm',choices=['control','penalty'],required=True)
    main(parser.parse_args())
