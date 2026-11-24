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
    assert args.arm=='control'
    start=0
    coefficient=0. if args.arm=='control' else .01
    entropy_coefficient=0. if args.arm=='control' else .01
    case_root=Path.cwd()/'results'/args.case;directory=case_root/args.arm
    directory.mkdir(parents=True,exist_ok=True)
    if (directory/'complete.json').exists():return
    raw=yaml.safe_load(Path(f'configs/paper_candidate_{args.case}_higen.yaml').read_text())
    epochs=raw['train']['max_epoch'];batch_size=raw['train']['batch_size']
    audit=json.loads((Path.cwd().parent/'data_audit.json').read_text())[args.case]
    raw['dataset']['max_num_nodes_all']=max(raw['dataset']['max_num_nodes_all'],max(audit['observed_max_nodes'])+1)
    raw['seed']=1234;raw['dataset'].update(data_path=str(Path.cwd().parent/'data'),is_overwrite_precompute=False,holdout_validation=True)
    raw['train'].update(wd=0.,is_resume=False,gradient_accumulation_steps=1)
    raw['model']['layer_type_gps']='CustomGatedGCN+BiasedTransformer'
    raw['model']['mask_bipart_attention']=True
    cfgfile=directory/'training.yaml';cfgfile.write_text(yaml.safe_dump(raw))
    config=get_config(str(cfgfile),exp_dir=str(directory/'runtime'),tag='training',gpu=0)
    config.use_amp,config.verbose=False,0
    import random
    random.seed(1234);np.random.seed(1234);torch.manual_seed(1234);torch.cuda.manual_seed_all(1234)
    runner=HiGeN_Runner(config)
    steps_per_epoch=math.ceil(runner.num_train/batch_size);target=epochs*steps_per_epoch
    assert runner.num_train>0 and runner.num_dev>0 and runner.num_test_gt>0
    for tag in ('train','dev','test'):
        ordered=sorted(zip(getattr(runner,'file_names_'+tag),getattr(runner,'graphs_'+tag)))
        setattr(runner,'file_names_'+tag,[x[0] for x in ordered]);setattr(runner,'graphs_'+tag,[x[1] for x in ordered])
    runner.stat_HG_pmf=PMF_stat_HG(runner.graphs_train);runner.stat_HG_pmf.compute_stat_of_degree(runner.graphs_train)
    config.model.stat_HG_pmf=runner.stat_HG_pmf;config.model.max_num_nodes=[max(int(a),int(b)+1) for a,b in zip(runner.stat_HG_pmf.max_num_nodes,audit['observed_max_nodes'])]
    assert all(a>=b for a,b in zip(config.model.max_num_nodes,audit['observed_max_nodes']))
    assert config.dataset.max_num_nodes_all>=max(config.model.max_num_nodes)
    assert config.gt.layers==8 and config.gt.dim_hidden==(128 if args.case=='enzyme' else 64) and config.model.num_mix_component==20
    assert config.train.lr==.0005 and config.train.optimizer=='Adam' and not config.train.lr_decay_epoch
    assert config.model.LP_model=='b10_m12_s1' and config.model.link_cntx_type=='cat72'
    assert config.dataset.holdout_validation and not config.dataset.is_overwrite_precompute
    hashes={str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in runner.file_names_train+runner.file_names_dev}
    write_json(directory/'data_manifest.json',hashes)
    effective=edict2dict(config);effective.pop('logger',None);effective['model'].pop('stat_HG_pmf',None)
    effective.update(lookup='corrected',usage_lambda=coefficient,entropy_beta=entropy_coefficient,case=args.case,gpu=torch.cuda.get_device_name(),deterministic=True)
    write_json(directory/'effective_configuration.json',effective)
    dataset=HigenData(config,runner.file_names_train,runner.num_train)
    class EpochStream(GraphStream):
        def next(self,size):
            if self.cursor==len(self.order):
                self.order=self.rng.permutation(len(self.order)).tolist();self.cursor=0
            chosen=self.order[self.cursor:self.cursor+size];self.cursor+=len(chosen)
            return chosen
    stream=EpochStream(runner.num_train,1234)
    from memory_monitor import MemoryMonitor
    memory=MemoryMonitor(directory)
    model=Graph_Gen_MultiLevels(config).to(config.device)
    optimizer=torch.optim.Adam(model.parameters(),lr=.0005,weight_decay=0.)
    warm=HigenData(config,runner.file_names_train,runner.num_train)
    with torch.no_grad():
        model.eval();model(warm.to_device(warm.collate_fn([warm[0],warm[1]]),config.device))
    del warm
    evaluator=PairEvaluator(config,runner,case_root,False)
    evaluator.generated_count=runner.num_dev
    evaluator.sampling_seeds=(1234,2345,3456)
    latest=directory/'latest.json'
    if latest.exists():
        source=Path(json.loads(latest.read_text())['checkpoint'])
        state=restore(source,model,optimizer,dataset,stream)
    else:
        state={'optimizer_step':0,'run_id':hashlib.sha256(f'defence-20261114/{args.case}/{args.arm}'.encode()).hexdigest()[:8],
            'input_chain':'start','start_model_sha256':state_digest(model),'case':args.case,'arm':args.arm,
            'usage_lambda':coefficient,'entropy_beta':entropy_coefficient,'parent_run_id':None}
        source=directory/'initial.pth';checkpoint(source,model,optimizer,state,dataset,stream)
    payload=load_payload(source)
    assert equal(payload['model'],model.state_dict()) and equal(payload['optimizer'],optimizer.state_dict())
    expected=digest({'python':payload['python_rng'],'numpy':payload['numpy_rng'],'torch':payload['torch_rng'].tolist(),
        'cuda':[v.tolist() for v in payload['cuda_rng']],'dataset':payload['dataset_rng'],'stream':payload['stream']})
    assert expected==randomness(dataset,stream)
    assert state['case']==args.case and state['arm']==args.arm
    write_json(directory/'restore_verified.json',{'model_optimizer_rng_exact':True,'step':state['optimizer_step'],'run_id':state['run_id']})
    del payload
    ids=[id(p) for group in optimizer.param_groups for p in group['params']]
    assert len(ids)==len(set(ids))
    def match():
        step=state['optimizer_step'];folder=case_root/'matching'
        evidence={'initial_state':state['start_model_sha256'],'data':digest(hashes),'rng':randomness(dataset,stream),'input_chain':state['input_chain']}
        write_json(folder/f'{args.arm}-{step:06d}.json',evidence)
        return  # Baseline-only: no objective peer in this batch.
        peer=folder/f'{"penalty" if args.arm=="control" else "control"}-{step:06d}.json';deadline=time.monotonic()+21600
        while not peer.exists():
            if STOP or time.monotonic()>deadline:raise RuntimeError('Peer barrier interrupted')
            time.sleep(1)
        assert json.loads(peer.read_text())==evidence,('Paired controls differ',step)
        print('MATCH_VERIFIED',args.case,args.arm,step,flush=True)
    def save():
        step=state['optimizer_step']
        path=directory/(f'step_{step:09d}.pth' if step==0 or step==target or step%(25*steps_per_epoch)==0 else 'state_latest.pth')
        checkpoint(path,model,optimizer,state,dataset,stream)
        write_json(latest,{'checkpoint':str(path),'optimizer_step':state['optimizer_step'],'run_id':state['run_id']})
    def next_batch():return next(iter(Microbatches(dataset,stream,1,batch_size,config.device)))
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
            ds=HigenData(config,runner.file_names_dev,runner.num_dev,tag='validation')
            for i in range(runner.num_dev):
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
        align=int(os.environ.get('HIGEN_ALIGN_STEP','0'))
        while state['optimizer_step']<align:
            model.train()
            class Catchup:
                count=1
                def __iter__(self):
                    batch=next_batch();state['input_chain']=hashlib.sha256((state['input_chain']+input_digest(batch)).encode()).hexdigest()
                    yield batch
            apply_accumulated_update(model,optimizer,Catchup());monitor.release();state['optimizer_step']+=1
        print('ALIGNED',args.case,args.arm,state['optimizer_step'],flush=True)
        before=randomness(dataset,stream);before_model=state_digest(model);preflight();assert before==randomness(dataset,stream)
        assert before_model==state_digest(model),'Preflight changed model state'
        save();match()
        metadata={'case':args.case,'treatment':args.arm,'usage_lambda':coefficient,'entropy_beta':entropy_coefficient,'seed':1234,'batch_size':batch_size,'epochs':epochs,'validation_every_epochs':25,'learning_rate':.0005,
            'start_step':start,'target_steps':target,'parent_run_id':state['parent_run_id']}
        training_rng=rng_state()
        with track_run('train',directory,metadata,step_metric='step',name=f'{args.case}-{args.arm}',
                       group='defence-20261114',run_id=state['run_id'],resume='must' if (directory/'wandb.json').exists() else 'never') as tracking:
            assert tracking is not None and tracking.id==state['run_id']
            write_json(directory/'wandb.json',{'url':tracking.url,'run_id':tracking.id});set_rng(training_rng)
            def log(values):
                row={'step':state['optimizer_step'],'epoch':state['optimizer_step']/steps_per_epoch,**values,**memory.metrics()}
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
                    values={**values,'loss/train_eval':values['train/eval_nll'],'loss/validation':values['validation/nll']}
                    import lzma,pickle
                    from utils.eval_helper import degree_stats,clustering_stats,orbit_stats_all,spectral_stats,simple_graph
                    from utils.sbm_monitor import graphs_from_files
                    reference=[simple_graph(g) for g in graphs_from_files(runner.file_names_dev)]
                    with lzma.open(eval_dir/'generated_graphs.pickle.xz','rb') as f:generated=[simple_graph(h[-1]) for h in pickle.load(f)]
                    emd_rows=[]
                    for offset in range(0,len(generated),evaluator.generated_count):
                        graphs=generated[offset:offset+evaluator.generated_count]
                        emd_rows.append({'degree':degree_stats(reference,graphs,is_parallel=False,kernel='gaussian_emd'),
                            'clustering':clustering_stats(reference,graphs,is_parallel=False,kernel='gaussian_emd'),
                            'orbits':orbit_stats_all(reference,graphs,kernel='gaussian_emd'),
                            'spectral':spectral_stats(reference,graphs,is_parallel=False,kernel='gaussian_emd')})
                    write_json(eval_dir/'emd_metrics.json',emd_rows)
                    for metric in emd_rows[0]:
                        values['validation/emd_'+metric]=float(np.mean([r[metric] for r in emd_rows]))
                        values['validation/emd_'+metric+'_std']=float(np.std([r[metric] for r in emd_rows],ddof=1))
                else:
                    with isolated_evaluation(model):v,records=evaluator.losses(model,runner.file_names_dev,'validation')
                    write_json(directory/f'validation_{step:06d}.json',{'scalars':v,'per_graph':records})
                    values={'loss/validation':v['nll'],'loss/validation_coarse':v['level_0/community_nll'],
                            'loss/validation_leaf':v['leaf_community_nll']+v['leaf_bipart_nll']}
                monitor.release();stats=validation_diagnostics()
                values.update({'mixture/validation_entropy':stats['normalized_entropy'],'mixture/validation_effective':stats['posterior_effective'],'mixture/validation_confident_wrong':stats['confident_wrong_99']})
                assert before==randomness(dataset,stream),'Evaluation altered training RNG'
                log(values);print('EVALUATED',args.case,args.arm,step,values['loss/validation'],stats['posterior_effective'],flush=True)
            probe()
            probe_steps=set()
            eval_steps=set(range(25*steps_per_epoch,target,25*steps_per_epoch))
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
                if step%steps_per_epoch==0 or STOP:
                    save();log({'loss/train':float(np.mean(rolling)),'mixture/train_usage_kl':float(np.mean(rolling_kl)),'mixture/train_entropy':float(np.mean(rolling_entropy))})
                    rolling.clear();rolling_kl.clear();rolling_entropy.clear()
                    if STOP:raise SystemExit(130)
                    match();print('TRAIN',args.case,args.arm,step,flush=True)
                if step in probe_steps:probe()
                if step in eval_steps:evaluate(full=True)
            evaluate(full=True);save()
            with preserve_rng():
                for path in list(directory.glob('validation_*.json'))+list((directory/'diagnostics').glob('*.json'))+list((directory/'evaluations').rglob('*')):
                    if path.is_file():tracking.save(str(path.resolve()),base_path=str(directory.resolve()),policy='now')
                tracking.summary['complete']=True
            write_json(directory/'complete.json',{'step':target,'run_id':state['run_id']})
        memory.close();runner.writer.close();print('COMPLETE',args.case,args.arm,target,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--case',choices=['enzyme','DD2','Ego2'],required=True)
    parser.add_argument('--arm',choices=['control','penalty'],required=True)
    main(parser.parse_args())
