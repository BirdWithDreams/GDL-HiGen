"""Final descriptive analysis of existing artifacts only. No model/metric forwards.
Run from repository root with .venv/bin/python -u -B <this file>.
"""
import csv,hashlib,json,lzma,math,pickle,sys,time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
import networkx as nx
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
OUT=Path(__file__).resolve().parent
from scripts import analyze_main_v1 as saved
NAMES={'ws0':'WS p=0','ws01':'WS p=0.1','ws1':'WS p=1','ba':'BA','imdb-a':'IMDB A','imdb-b':'IMDB B'}
CONDITIONS=list(NAMES);STEPS=[5000,10000,15000]
HASHES={};ISSUES=[];CHECKS=Counter()

def sha(p):
    p=Path(p);v=hashlib.sha256(p.read_bytes()).hexdigest();key=str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
    if key in HASHES and HASHES[key]!=v:raise RuntimeError('Input changed during analysis: '+key)
    HASHES[key]=v;return v

def read(p):sha(p);return json.loads(Path(p).read_text())
def load(p):
    sha(p)
    with (lzma.open(p,'rb') if str(p).endswith('.xz') else open(p,'rb')) as f:return pickle.load(f)
def checkpoint(p):sha(p);return torch.load(p,map_location='cpu',weights_only=False)
def canonical(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def check(ok,label):
    CHECKS['checks']+=1
    if not ok:ISSUES.append(label)
def csvout(name,rows):
    if not rows:return
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        fields=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fields);w.writeheader()
        w.writerows({k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in rows)
def dump(name,value):(OUT/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def sig(levels):
    return [(sorted(map(int,g.nodes())),sorted((min(int(u),int(v)),max(int(u),int(v)),float(d.get('edge_weight',d.get('weight',1)))) for u,v,d in g.edges(data=True)),sorted((int(n),tuple(map(int,[] if d.get('child_nodes') is None else d['child_nodes']))) for n,d in g.nodes(data=True))) for g in levels]
def mean(x):return float(np.mean(x))
def stats(x,prefix=''):
    a=np.asarray(x,dtype=float)
    return {prefix+'mean':mean(a),prefix+'median':float(np.median(a)),prefix+'p95':float(np.quantile(a,.95)),prefix+'p99':float(np.quantile(a,.99)),prefix+'max':float(a.max())}

def main():
    started=time.perf_counter();matrix=read(ROOT/'configs/main_v1/matrix.json');manifest=read(ROOT/'reports/main-experiments-v1/manifest.json')
    check(sha(ROOT/'configs/main_v1/matrix.json')==manifest['matrix_sha256'],'matrix seal')
    records=saved.collect();csvout('per_seed_all',records['rows']);csvout('aggregate_all',records['aggregate']);csvout('paired_B_minus_A',records['paired_B_minus_A']);csvout('paired_summary',records['paired_summary']);csvout('baseline_per_seed',records['calibration_rows']);csvout('baseline_aggregate',records['calibration_aggregate'])
    expected_contract=dict(kernel='laplacian_tv',bandwidth=1.,clustering_bins=100,projection='positive_weight_binary',baseline_attempts_per_edge=20)
    trainrows=[];phases=[];generationrows=[];sample_rows=[];community_rows=[];source_rows=[];baseline_rows=[];curves={};identities={};inits={};rootlists={};refs={};cache_seen=set();all_graphs={};reference_graphs={};warnings=Counter();archive_failures=[]
    code_seen={}
    for j in matrix['jobs']:
        run=ROOT/j['run_dir'];job=j['job'];cond=j['condition'];print('Verifying',job,flush=True)
        identity=read(run/'identity.json');identities[job]=identity
        check(canonical(identity)==manifest['jobs'][job]['identity_sha256'],job+' identity/seal')
        check(sha(ROOT/j['config'])==manifest['jobs'][job]['config_sha256'],job+' config')
        for file,digest in identity['code'].items():
            if file not in code_seen:code_seen[file]=sha(ROOT/file)
            check(code_seen[file]==digest,job+' source '+file)
        p=identity['protocol'];s=p['training'];r=identity['resolved_model']
        check((s['lr'],s['max_updates'],s['batch_size'],s['gradient_clip_norm'],s['early_stopping'])==(.0001,15000,2,None,False),job+' frozen budget')
        check(p['numerics']['likelihood']=='masked-logsumexp-v2' and p['numerics']['batchnorm_validation']=='train_only_parent_gps_cumulative_v1',job+' numerical policy')
        check(p['evaluation']==expected_contract,job+' metric contract')
        check([r['model'][k] for k in ['embedding_dim','hidden_dim','hidden_dim_gps','num_GNN_layers','layers_gps','num_mix_component']]==[64,64,64,2,8,6],job+' architecture')
        check((r['gt']['n_heads'],r['gt']['layer_type'])==(4,'CustomGatedGCN+Transformer'),job+' attention')
        c=identity['source_cache'];v=identity['validation_cache'];ids=c['split_source_ids'];split=c['manifest']['splits']
        check([len(ids[k]) for k in ['train','dev','test']]==[84,12,24],job+' split counts')
        check(not (set(ids['train'])&set(ids['dev']) or set(ids['train'])&set(ids['test']) or set(ids['dev'])&set(ids['test'])),job+' identity disjoint')
        check(identity['fitting']['source_ids']==ids['train'] and identity['calibration']['source_ids']==ids['train'],job+' train-only fits')
        check((c['manifest']['identity']['coarsening_alg'],c['manifest']['identity']['num_levels'],c['manifest']['identity']['node_order'])==('SC0',2,'BFSDC'),job+' hierarchy policy')
        check(c['manifest']['identity']['coarsening_seed']==(7001 if cond=='imdb-b' else 2718),job+' SC0 offset')
        for cache in [c,v]:
            folder=Path(cache['folder'])
            if str(folder) in cache_seen:continue
            cache_seen.add(str(folder))
            for file,digest in cache['hashes'].items():check(sha(folder/file)==digest,str(folder/file)+' cache hash')
            raw=load(folder/'raw_graphs.pickle')
            for tag in ['train','dev','test']:
                for index,path in zip(cache['manifest']['splits'][tag],cache['paths'][tag]):
                    hg=load(Path(path))[0];sizes=[int(part.num_nodes) for part in hg[-1].part_ls]
                    g=raw[index];communities=[];nxlevels=hg.to_networkx(level='all',add_child_cluster=True,add_node_parts=False)
                    leaf=nxlevels[-1];coarse=nxlevels[0]
                    check(len(leaf)==len(g) and leaf.number_of_edges()==g.number_of_edges(),str(path)+' source counts')
                    for _,d in coarse.nodes(data=True):communities.append(set(map(int,d['child_nodes'])))
                    modularity=nx.community.modularity(leaf,communities,weight=None) if leaf.number_of_edges() else 0
                    source_rows.append(dict(condition=cond,cache_id=cache['manifest']['cache_id'],split=tag,source_id=cache['source_ids'][index],nodes=len(g),edges=g.number_of_edges(),density=nx.density(g),mean_degree=2*g.number_of_edges()/len(g),mean_clustering=nx.average_clustering(g),triangles=sum(nx.triangles(g).values())//3,connected=nx.is_connected(g),communities=len(sizes),community_sizes=sizes,modularity=modularity))
            # Store raw reference samples once; no labels or features enter analysis.
            key='imdb' if cond.startswith('imdb') else cond
            if key not in reference_graphs:
                reference_graphs[key]={tag:[raw[i] for i in cache['manifest']['splits'][tag]] for tag in ['train','dev','test']}
        init=read(run/'initialization.json');inits[job]=init
        completion=read(run/'completion.json')
        check(completion['reason']=='fixed_update_budget' and completion['optimizer_step']==15000,job+' complete')
        sha(run/'history.csv')
        with (run/'history.csv').open() as f:history=list(csv.DictReader(f))
        check([int(h['optimizer_step']) for h in history]==list(range(1,15001)),job+' complete history')
        loss=np.array([float(h['train_loss']) for h in history]);grad=np.array([float(h['gradient_norm_pre_clip']) for h in history]);lr=np.array([float(h['learning_rate']) for h in history]);val=[(int(h['optimizer_step']),float(h['validation_loss'])) for h in history if h['validation_loss']!='']
        check(np.isfinite(loss).all() and np.isfinite(grad).all() and np.isfinite([x[1] for x in val]).all(),job+' finite logs')
        check((lr==.0001).all(),job+' constant LR')
        check([x[0] for x in val]==list(range(250,15001,250)),job+' validation schedule')
        check(all(float(h['gradient_norm_post_clip'])==float(h['gradient_norm_pre_clip']) for h in history),job+' clipping disabled')
        curves[job]=dict(loss=loss,gradient=grad,validation=val,history=history)
        trainrow=dict(job=job,condition=cond,seed=j['training_seed'],updates=15000,initial_loss=loss[0],final_loss=loss[-1],final_validation=val[-1][1],best_validation=min(x[1] for x in val),best_validation_step=min(val,key=lambda x:x[1])[0],logged_update_seconds=sum(float(h['update_seconds']) for h in history),logged_validation_seconds=sum(float(h['validation_seconds']) for h in history),**stats(grad,'grad_'))
        for bound in [10,100,1000,10000]:trainrow['gradient_gt_'+str(bound)]=int((grad>bound).sum())
        trainrow['parameter_count']=init['materialized_before_updates']['initialized_trainable_parameters'];trainrow['unused_lazy_tensors']=len(init['materialized_before_updates']['uninitialized_parameter_tensors'])
        trainrow['numerical_failure_files']=[]
        for fail in run.glob('*failure*.jsonl'):
            sha(fail);rows=[json.loads(line) for line in fail.read_text().splitlines()];archive_failures.extend(dict(job=job,file=str(fail.relative_to(ROOT)),**row) for row in rows);trainrow['numerical_failure_files'].append(str(fail.relative_to(ROOT)))
        logs=list((ROOT/'exp/main-research-v1/logs').glob('*'+job+'-train.log'))
        for log in logs:
            sha(log)
            for line in log.read_text().splitlines():
                if 'UserWarning:' in line:warnings[line.split('UserWarning:')[-1].strip()]+=1
        trainrows.append(trainrow)
        for a,b in [(1,5000),(5001,10000),(10001,15000)]:
            phases.append(dict(job=job,condition=cond,seed=j['training_seed'],start=a,end=b,mean_train_loss=mean(loss[a-1:b]),median_validation=float(np.median([x[1] for x in val if a<=x[0]<=b])),**stats(grad[a-1:b],'grad_')))
        compat=read(run/'generation-compatibility-v1.json');check(compat['adapter_sha256']==sha(ROOT/'scripts/main_generation_compat_v1.py') and compat['frozen_runner_sha256']==sha(ROOT/'scripts/main_research_v1.py'),job+' adapter provenance')
        for step in STEPS:
            cp=run/f'checkpoints/step_{step:08d}.pt';state=checkpoint(cp)
            check(state['optimizer_step']==step and state['identity_sha256']==canonical(identity),job+f' checkpoint {step}')
            check(state['training']==s and state['scheduler']['completed']==step and state['scheduler']['stage_budget']==15000,job+f' optimizer/scheduler {step}')
            check(all(torch.isfinite(x).all().item() for x in state['model'].values() if torch.is_tensor(x) and not isinstance(x,torch.nn.parameter.UninitializedParameter)),job+f' finite checkpoint {step}')
            CHECKS['checkpoints']+=1
            dest=run/f'generation-step-{step:08d}';done=read(dest/'generation-complete.json');prov=read(dest/'provenance.json');sampling=read(dest/'sampling.json');roots=sampling['root_statistics'];rootlists[(job,step)]=roots
            check(done['binding']==dict(checkpoint_sha256=sha(cp),identity_sha256=canonical(identity),seed=j['sampling_seed'],count=60),job+f' generation binding {step}')
            for file,digest in done['hashes'].items():check(sha(dest/file)==digest,job+f' export hash {step} {file}')
            check(prov['checkpoint_sha256']==sha(cp) and prov['run_identity_sha256']==canonical(identity) and prov['generated_sha256']==sha(dest/'generated.pickle.xz') and prov['sampling_metadata_sha256']==sha(dest/'sampling.json'),job+f' provenance {step}')
            check(prov['fit_source_ids']==ids['train'] and sampling['fit_source_ids']==ids['train'],job+f' generation train fit {step}')
            check(sampling['seed']==j['sampling_seed'] and sampling['resets_inside_loop']==0 and len(roots)==60 and all(tuple(row) in map(tuple,identity['fitting']['root_statistics']) for row in roots),job+f' roots {step}')
            check(all(a['torch_after']==b['torch_before'] for a,b in zip(sampling['rng'],sampling['rng'][1:])),job+f' RNG continuity {step}')
            check(sampling['calibration']['training_graph_count']==84 and sampling['calibration']['batches']==42 and sampling['calibration']['target_seed']==9100001 and all(x==42 for x in sampling['calibration']['calibrated_module_counts'].values()),job+f' BN fitting {step}')
            check(sampling['inference_bn_artifact_sha256']==sha(dest/'inference-bn-buffers.pt'),job+f' BN artifact {step}')
            check(sampling.get('nonfinite_results',0)==0,job+f' generation finite {step}')
            graphs=load(dest/'generated.pickle.xz');all_graphs[(job,step)]=graphs
            check(len(graphs)==60 and len(list(dest.glob('sample-*.pt')))==60,job+f' sample count {step}')
            initial=checkpoint(dest/'sampling-start.pt');check(initial['roots']==roots and initial['binding']==done['binding'],job+f' journal start {step}')
            for i in range(60):
                draw=checkpoint(dest/f'sample-{i:03d}.pt')
                check(draw['sample']==i and draw['binding']==done['binding'] and sig(draw['graph'])==sig(graphs[i]),job+f' sample export {step}/{i}')
                check(draw['torch_before']==sampling['rng'][i]['torch_before'] and draw['torch_after']==sampling['rng'][i]['torch_after'] and hashlib.sha256(draw['rng_after']['torch'].numpy().tobytes()).hexdigest()==draw['torch_after'],job+f' saved RNG {step}/{i}')
            for splitname,dirname,tag in [('validation','validation-evaluation','dev')]+([('test','test-final-evaluation','test')] if step==15000 else []):
                ev=read(dest/dirname/'metrics.json');m=ev['metrics'];refs[(cond,splitname)]=ev['reference_source_ids']
                check(ev['reference_source_ids']==ids[tag] and m['reference_count']==len(ids[tag]) and m['generated_count']==60,job+f' evaluation IDs/count {step} {splitname}')
                check(ev['stage']==('final' if splitname=='test' else 'development') and ev['evaluation_contract']==expected_contract and ev['protocol_sha256']==canonical(p),job+f' evaluation route {step} {splitname}')
                check(ev['sample_provenance_sha256']==sha(dest/'provenance.json') and ev['sample_provenance']==prov,job+f' evaluation chain {step} {splitname}')
                for file,digest in ev['evaluation_code_sha256'].items():check(sha(ROOT/file)==digest,job+' evaluation code '+file)
                check(len(m.get('validity',[]))==60 and len(m.get('per_graph',[]))==60 and not m.get('metrics_unavailable'),job+f' no exclusions {step} {splitname}')
                CHECKS['evaluations']+=1
                if splitname=='validation':evalm=m
            cm=read(dest/'community-diagnostics.json')['communities'];trace=read(dest/'completion-diagnostics.json')
            check(all(x.get('error') is None for x in cm),job+f' community observability {step}')
            for row in cm:community_rows.append(dict(job=job,condition=cond,seed=j['training_seed'],step=step,**row))
            internal_deficit=sum(row['parent_internal_budget']-row['weighted_internal_mass'] for row in cm)
            atcap=[row for row in cm if row['nodes']==identity['hierarchy_statistics']['max_num_nodes'][-1]]
            cap_deficit=[row for row in atcap if row['parent_internal_budget']>row['weighted_internal_mass']]
            tracelevels=sorted({row['level'] for sample in trace['samples'] for row in sample['communities']})
            generationrows.append(dict(job=job,condition=cond,seed=j['training_seed'],step=step,samples=60,seconds=sampling['seconds'],nonfinite=sampling.get('nonfinite_results',0),basic_valid=evalm['basic_valid_count'],hierarchy_valid=evalm['hierarchy_valid_count'],internal_deficit=internal_deficit,communities_at_cap=len(atcap),underfilled_at_cap=len(cap_deficit),graphs_underfilled_at_cap=len({row['sample'] for row in cap_deficit}),trace_levels=tracelevels))
            for i,(g,valid,w) in enumerate(zip(evalm['per_graph'],evalm['validity'],evalm['weight_diagnostics'])):
                sample_rows.append(dict(job=job,condition=cond,seed=j['training_seed'],step=step,sample=i,**g,**{k:v for k,v in valid.items() if k!='sample'},**w,requested_nodes=roots[i][1],requested_mass=roots[i][2],root_mass_deficit=roots[i][2]-w['weighted_mass']))
            CHECKS['generation_sets']+=1;CHECKS['generated_graphs']+=len(graphs)
            del state
        for alias in ['latest.pt','final.pt']:
            state=checkpoint(run/'checkpoints'/alias)
            check(state['optimizer_step']==15000 and state['identity_sha256']==canonical(identity),job+' final alias '+alias)
        numerics=[]
        for file in run.glob('numerics-through-*.json'):
            d=read(file);numerics.append(dict(file=str(file.relative_to(ROOT)),calls=d.get('multinomial_calls'),nonfinite=d.get('nonfinite_results')))
            check(d.get('nonfinite_results',0)==0,job+' numerical record '+file.name)
        trainrow['numerics']=numerics
    # Matched RQ2: exact source-order/initialization/root draw checks.
    paircontrols=[]
    for seed in [51101,52202,53303]:
        a=f'imdb-a-seed{seed}';b=f'imdb-b-seed{seed}';ia,ib=identities[a],identities[b]
        control=dict(seed=seed,initial_weights_equal=inits[a]['materialized_before_updates']['initialized_parameter_sha256']==inits[b]['materialized_before_updates']['initialized_parameter_sha256'],order_equal=[h['source_indices'] for h in curves[a]['history']]==[h['source_indices'] for h in curves[b]['history']],root_requests_equal=all(rootlists[(a,step)]==rootlists[(b,step)] for step in STEPS),raw_hash_equal=ia['source_cache']['hashes']['raw_graphs.pickle']==ib['source_cache']['hashes']['raw_graphs.pickle'],common_validation_cache=ia['validation_cache']==ib['validation_cache'],same_eval_reference=refs[('imdb-a','test')]==refs[('imdb-b','test')])
        for key,value in control.items():
            if key!='seed':check(value,f'IMDB pair {seed} {key}')
        paircontrols.append(control)
    # Baselines: authenticate saved graphs; no random graphs are generated here.
    for cohort in ['ws0','ws01','ws1','ba','imdb']:
        cond='imdb-a' if cohort=='imdb' else cohort;j=next(j for j in matrix['jobs'] if j['condition']==cond);cache=identities[j['job']]['source_cache'];ids=cache['split_source_ids']['train'];train=reference_graphs[cohort]['train'];index=dict(zip(ids,train))
        folder=ROOT/'exp/main-research-v1/calibration'/cohort
        for seed in matrix['baseline_seeds']:
            d=folder/f'baseline-{seed}';prov=read(d/'provenance.json')
            check(prov['fit_source_ids']==ids and prov['raw_sha256']==cache['hashes']['raw_graphs.pickle'] and prov['contract']==expected_contract,cohort+f' baseline fit {seed}')
            draws=prov['metadata']['draws'];check(len(draws)==60 and all(x['training_source_id'] in ids for x in draws),cohort+' baseline draws')
            for filename,digest in prov['files'].items():
                check(sha(d/filename)==digest,cohort+' baseline hash '+filename);graphs=load(d/filename);check(len(graphs)==60,cohort+' baseline count')
                for g,draw in zip(graphs,draws):
                    check(len(g)==draw['nodes'] and draw['attempts']==20*index[draw['training_source_id']].number_of_edges(),cohort+' baseline size/attempts')
                    if filename.startswith('degree_switch'):check(dict(g.degree())==dict(index[draw['training_source_id']].degree()),cohort+' preserved degree')
                for splitname,tag in [('validation','dev'),('test','test')]:
                    ev=read(d/f'{splitname}-{filename}.json')
                    check(ev['artifact_sha256']==digest and ev['reference_source_ids']==cache['split_source_ids'][tag] and ev['provenance']==prov,cohort+' baseline reference chain')
                    baseline_rows.append(dict(cohort=cohort,method=filename.split('.')[0],seed=seed,split=splitname,**saved.flatten(ev['metrics'])))
                    CHECKS['baseline_evaluations']+=1
                CHECKS['baseline_graphs']+=60
        for splitname,count in [('validation',12),('test',24)]:
            for seed in matrix['real_real_seeds']:
                rr=read(folder/f'real-real-{splitname}-{seed}.json')
                check(rr['fit_source_ids']==ids and len(rr['left_ids'])==count and len(rr['right_ids'])==60 and not set(rr['left_ids'])&set(rr['right_ids']) and set(rr['left_ids']+rr['right_ids'])<=set(ids),cohort+' real-real disjoint')
                CHECKS['real_real_comparisons']+=1
    # Constructor recovery: authenticate pre-decoder failure and unchanged journal.
    d=ROOT/'exp/main-research-v1/ws0/seed1101/generation-step-00005000';recovery=read(d/'reviewed-root-type-failure-v1/recovery.json');failure=read(d/'reviewed-root-type-failure-v1/failure.json')
    check(recovery['original_failure_sha256']==sha(d/'reviewed-root-type-failure-v1/failure.json') and recovery['sampling_start_sha256']==sha(d/'sampling-start.pt') and recovery['adapter_sha256']==sha(ROOT/'scripts/main_generation_compat_v1.py'),'recovery provenance')
    check(failure['committed_samples']==0 and 'int' in failure['error'],'pre-decoder failure')
    sha(ROOT/'reports/main-experiments-v1/root-type-recovery/tests.log')
    csvout('training_runs',trainrows);csvout('training_phases',phases);csvout('generation_runs',generationrows);csvout('generated_per_graph',sample_rows);csvout('generated_communities',community_rows);csvout('source_graphs',source_rows);csvout('baseline_verified',baseline_rows);csvout('rq2_pair_controls',paircontrols)
    for name,rows in [('primary_per_seed',[r for r in records['rows'] if r['split']=='test']),('primary_aggregate',[r for r in records['aggregate'] if r['split']=='test']),('primary_paired',[r for r in records['paired_B_minus_A'] if r['split']=='test'])]:csvout(name,rows)
    dump('verification.json',dict(checks=dict(CHECKS),issues=ISSUES,pair_controls=paircontrols,archived_training_failures=archive_failures,warnings=dict(warnings),recovery=recovery,seconds=time.perf_counter()-started,scope='Existing artifacts and descriptive statistics only; no model construction, forwards, optimizer updates, random graph generation or metric reevaluation'))
    # Sidecar machine-readable data allow plotting/reporting without reloading weights.
    dump('analysis-data.json',dict(records=records,training=trainrows,phases=phases,generation=generationrows,source=source_rows,samples=sample_rows,communities=community_rows))
    dump('input-sha256.json',HASHES)
    print('Verification:',dict(CHECKS),'ISSUES:',ISSUES,flush=True)
    return records,curves,all_graphs,reference_graphs

if __name__=='__main__':main()
