"""Phase B saved-record analysis only. No model construction/forward/evaluator.

Checkpoint deserialization is used only to inspect existing Adam/model tensors.
"""
from pathlib import Path
from collections import Counter
import csv,hashlib,json,math,os
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
os.environ['MPLCONFIGDIR']=str(HERE/'mpl-cache')
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
STEPS=[5000,10000,15000];COLORS={5000:'#2878b5',10000:'#e28b25',15000:'#3b9c68'}

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,data):(HERE/(name+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def csvout(name,rows):
    if not rows:return
    with (HERE/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def summary(values):
    a=np.asarray(values,dtype=float)
    return dict(count=len(a),mean=float(a.mean()),median=float(np.median(a)),p95=float(np.quantile(a,.95)),p99=float(np.quantile(a,.99)),min=float(a.min()),max=float(a.max()),sample_sd=float(a.std(ddof=1)) if len(a)>1 else 0.)
def frequencies(a):return dict(Counter(str(x) for x in a))
def md(headers,rows):return '| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in rows)
def plot(fig,name):
    fig.tight_layout();fig.savefig(HERE/(name+'.png'),dpi=170);fig.savefig(HERE/(name+'.pdf'));plt.close(fig)
def expanded(freq):return [int(v) for v,count in freq.items() for _ in range(count)]


def main():
    torch.set_num_threads(1)
    if (HERE/'results.json').exists():raise FileExistsError('Preserve completed analysis')
    paths={'WS p=0':ROOT/'exp/protocol-engineering/phase-b-ws0-a','IMDB A':ROOT/'exp/protocol-engineering/phase-b-imdb-a'}
    parent=ROOT/'exp/protocol-engineering/lr-phase-a-ws0-a'
    inputs=[p for d in list(paths.values())+[parent,ROOT/'reports/development-phase-b/comparison-01'] for p in d.rglob('*') if p.is_file()]
    inputs += [ROOT/p for p in ['configs/protocol/phase_b_ws0.yaml','configs/protocol/phase_b_imdb_a.yaml','reports/development-phase-b/README.md','reports/numerical-stability-v2/REPORT.md','reports/lr-pilot-phase-a/analysis-01/REPORT.md']]
    guard={str(p.relative_to(ROOT)):sha(p) for p in inputs};save('inputs-sha256',guard)
    histories={};train={};blocks=[];vals=[];spikes=[];generation=[];communities=[];samples=[];optimizer=[];costs={};diagnostics={};missing=[];kernel=None
    for condition,path in paths.items():
        with (path/'history.csv').open() as f:h=list(csv.DictReader(f))
        histories[condition]=h;assert [int(r['optimizer_step']) for r in h]==list(range(1,15001))
        identity=read(path/'identity.json');settings=read(path/'protocol.json');completion=read(path/'completion.json')
        assert completion['optimizer_step']==15000 and completion['reason']=='fixed_update_budget' and not completion['early_stopping']
        assert settings['training']['lr']==.0005 and settings['training']['gradient_clip_norm'] is None
        assert settings['training']['schedule']=={'name':'constant','horizon_updates':30000}
        assert all(float(r['learning_rate'])==.0005 for r in h)
        assert all(float(r['gradient_norm_pre_clip'])==float(r['gradient_norm_post_clip']) for r in h)
        if condition=='WS p=0':
            with (parent/'history.csv').open() as f:old=list(csv.DictReader(f))
            assert h[:5000]==old
            lineage=read(path/'lineage.json')['source'];assert sha(ROOT/lineage['checkpoint'])==lineage['checkpoint_sha256']
        loss=np.array([float(r['train_loss']) for r in h]);g=np.array([float(r['gradient_norm_pre_clip']) for r in h]);vrows=[r for r in h if r['validation_loss']]
        assert len(vrows)==60 and [int(r['optimizer_step']) for r in vrows]==list(range(250,15001,250))
        v=np.array([float(r['validation_loss']) for r in vrows]);assert np.isfinite(loss).all() and np.isfinite(g).all() and np.isfinite(v).all()
        num=read(path/'numerics-through-00015000.json');extra=num['validation']
        if condition=='WS p=0':extra=read(parent/'numerics-through-00005000.json')['validation']+extra
        assert len(extra)==60
        bn_counts=[]
        for row,e in zip(vrows,extra):
            assert float(row['validation_loss'])==e['calibrated_eval_loss']
            assert e['metadata']['parameters_unchanged'] and e['metadata']['training_graph_count']==84 and e['metadata']['passes']==1 and not e['metadata']['dropout']
            assert e['fit_source_ids']==identity['source_cache']['split_source_ids']['train']
            bn_counts.extend(e['metadata']['calibrated_module_counts'].values())
            vals.append(dict(condition=condition,step=int(row['optimizer_step']),calibrated_loss=float(row['validation_loss']),ordinary_loss=e['ordinary_eval_loss']))
        failures=[]
        for f in path.rglob('*failure*.json*'):
            failures.extend([json.loads(line) for line in f.read_text().splitlines() if line.strip()] if f.suffix=='.jsonl' else [read(f)])
        train[condition]=dict(updates=15000,new_stage_updates=10000 if condition=='WS p=0' else 15000,
            completion=completion,initial_loss=float(loss[0]),final_loss=float(loss[-1]),gradient=summary(g),
            best_validation=float(v.min()),best_validation_step=int(vrows[int(v.argmin())]['optimizer_step']),final_validation=float(v[-1]),
            failure_records=failures,nonfinite_log_values=int((~np.isfinite(loss)).sum()+(~np.isfinite(g)).sum()+(~np.isfinite(v)).sum()),
            nonfinite_multinomial=num['nonfinite_results'],spikes={str(t):int((g>t).sum()) for t in [10,100,1000,10000,100000]},
            bn_metadata=dict(calibrated_modules=len(extra[0]['metadata']['calibrated_module_counts']),min_calls=min(bn_counts),max_calls=max(bn_counts),
                parameters_unchanged_all=True,ordinary_loss=summary([e['ordinary_eval_loss'] for e in extra])))
        for lo,hi in [(1,5000),(5001,10000),(10001,15000)]:
            block=h[lo-1:hi];gg=g[lo-1:hi];ll=loss[lo-1:hi];vv=[float(r['validation_loss']) for r in block if r['validation_loss']]
            blocks.append(dict(condition=condition,start=lo,end=hi,training_mean=float(ll.mean()),training_median=float(np.median(ll)),
                validation_mean=float(np.mean(vv)),validation_median=float(np.median(vv)),gradient_median=float(np.median(gg)),gradient_p95=float(np.quantile(gg,.95)),gradient_p99=float(np.quantile(gg,.99)),gradient_max=float(gg.max()),
                **{f'gradient_gt_{t}':int((gg>t).sum()) for t in [10,100,1000,10000,100000]},
                update_seconds=sum(float(r['update_seconds']) for r in block),validation_seconds=sum(float(r['validation_seconds']) for r in block)))
        for i in np.flatnonzero(g>1000):spikes.append(dict(condition=condition,step=int(i+1),gradient=float(g[i]),train_loss=float(loss[i])))
        refs=read(path/'community-references.json');ref_sizes={split:[v for graph in r['graphs'] for v in graph['community_sizes']] for split,r in refs['splits'].items()}
        diagnostics[condition]=dict(reference_communities={s:summary(values) for s,values in ref_sizes.items()},
            reference_community_frequencies={s:frequencies(values) for s,values in ref_sizes.items()},
            current_code_hash_mismatches=[p for p,value in identity['code'].items() if not (ROOT/p).exists() or sha(ROOT/p)!=value])
        requests=None;step_records=[]
        for step in STEPS:
            d=path/f'generation-step-{step:08d}';metrics=d/'validation-evaluation/metrics.json';csfile=d/'community-diagnostics.json'
            if condition=='WS p=0' and step==5000:
                pointer=read(path/'inherited-evaluations/step_00005000.json');metrics=Path(pointer['source_metrics']);assert sha(metrics)==pointer['source_metrics_sha256']
                d=metrics.parents[1];csfile=path/'inherited-evaluations/communities_00005000.json'
            if not metrics.exists():missing.append(dict(condition=condition,step=step,path=str(metrics)));continue
            evaluation=read(metrics);m=evaluation['metrics'];sampling=read(d/'sampling.json');p=read(d/'provenance.json');cr=read(csfile)
            assert evaluation['reference_split']=='validation' and evaluation['stage']=='development'
            assert evaluation['reference_source_ids']==identity['validation_cache']['split_source_ids']['dev']
            assert not set(evaluation['reference_source_ids'])&set(identity['fitting']['source_ids'])
            assert evaluation['sample_provenance_sha256']==sha(d/'provenance.json') and evaluation['sample_provenance']==p
            parent_identity=read(Path(p['run_dir'])/'identity.json')
            assert p['run_identity_sha256']==hashlib.sha256(json.dumps(parent_identity,sort_keys=True).encode()).hexdigest()
            for key in ['generated','checkpoint','sampling_metadata']:assert sha(p[key+'_path'])==p[key+'_sha256']
            assert sha(d/'inference-bn-buffers.pt')==sampling['inference_bn_artifact_sha256']
            assert sampling['seed']==601101 and sampling['resets_inside_loop']==0
            assert all(sampling['rng'][i]['torch_after']==sampling['rng'][i+1]['torch_before'] for i in range(59))
            if requests is None:requests=sampling['root_statistics']
            assert requests==sampling['root_statistics']
            assert len(m['per_graph'])==m['generated_count']==60 and not cr['summary']['errors']
            if kernel is None:kernel=m['kernel']
            assert kernel==m['kernel']
            cap=int(identity['resolved_model']['model']['max_num_nodes'][1]);rows=cr['communities']
            for r in rows:communities.append(dict(condition=condition,step=step,**r))
            unmet=[r for r in rows if abs(r['weighted_internal_mass']-r['parent_internal_budget'])>1e-7]
            bad_ids={r['sample'] for r in m['validity'] if not r['hierarchy_valid']}
            assert bad_ids=={r['sample'] for r in unmet}
            for i,row in enumerate(m['per_graph']):samples.append(dict(condition=condition,step=step,sample=i,requested_nodes=requests[i][1],requested_mass=requests[i][2],**row,
                hierarchy_valid=m['validity'][i]['hierarchy_valid'],hierarchy_error=m['validity'][i]['hierarchy_error']))
            sizes=[r['nodes'] for r in rows];weights=m['weight_diagnostics'];cs_counts=Counter(r['sample'] for r in rows)
            record=dict(condition=condition,step=step,samples=60,basic_valid=m['basic_valid_count'],hierarchy_valid=m['hierarchy_valid_count'],
                connectivity=m['connectivity_fraction'],degree_mmd2=m['psd_mmd2_degree'],clustering_mmd2=m['psd_mmd2_clustering'],
                topology_classes=m['diversity']['exact_topology_classes'],uniqueness=m['diversity']['uniqueness_fraction'],
                node_count_frequencies=frequencies(m['nodes']['generated']),community_frequencies=frequencies(sizes),community_sizes=summary(sizes),
                mean_communities_per_graph=float(np.mean(list(cs_counts.values()))),community_loop_cap=cap,
                at_cap_communities=sum(n==cap for n in sizes),underspent_communities=len(unmet),
                communities_above_training_max=sum(n>max(ref_sizes['train']) for n in sizes),hierarchy_failures=[r for r in m['validity'] if not r['hierarchy_valid']],
                binary_edges_mean=float(np.mean([w['binary_edges'] for w in weights])),weighted_mass_mean=float(np.mean([w['weighted_mass'] for w in weights])),
                maximum_edge_weight=max(w['maximum_weight'] for w in weights),requested_mass_mean=float(np.mean([r[2] for r in requests])),
                requested_vs_realized_node_absolute_error=float(np.mean([abs(r[1]-n) for r,n in zip(requests,m['nodes']['generated'])])),
                generation_seconds=sampling['seconds'],metrics_path=str(metrics.relative_to(ROOT)),
                reference_edges_mean=float(np.mean([r*(n-1)*n/2 for r,n in zip(m['density']['reference'],m['nodes']['reference'])])))
            for name in ['nodes','density','mean_degree','mean_clustering','triangles']:
                record[name+'_mean']=m[name]['generated_mean'];record[name+'_reference_mean']=m[name]['reference_mean'];record[name+'_w1']=m[name]['wasserstein_1'];record[name+'_distribution']=summary(m[name]['generated'])
            generation.append(record);step_records.append(record)
            # Existing state tensors only; NO model construction or forward.
            state=torch.load(path/f'checkpoints/step_{step:08d}.pt',map_location='cpu',weights_only=False)
            assert state['optimizer_step']==step and len(state['history'])==step
            assert state['identity_sha256']==hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
            assert state['scheduler']['completed']==step and state['scheduler']['stage_budget']==15000 and state['scheduler']['total']==30000
            states=list(state['optimizer']['state'].values());steps=[float(v['step']) for v in states]
            tensors=[v for v in state['model'].values() if isinstance(v,torch.Tensor) and not torch.nn.parameter.is_lazy(v)]
            finite=all(torch.isfinite(v).all().item() for v in tensors)
            first=sum(float(v['exp_avg'].double().square().sum()) for v in states);second=sum(float(v['exp_avg_sq'].double().sum()) for v in states)
            assert finite and all(torch.isfinite(v[k]).all().item() for v in states for k in ['exp_avg','exp_avg_sq'])
            groups=state['optimizer']['param_groups'];assert all(v['lr']==.0005 and v['weight_decay']==0 for v in groups)
            optimizer.append(dict(condition=condition,step=step,optimizer_states=len(states),parameter_step_min=min(steps),parameter_step_max=max(steps),
                lr=groups[0]['lr'],betas=groups[0]['betas'],eps=groups[0]['eps'],all_model_optimizer_tensors_finite=True,
                adam_first_moment_l2=math.sqrt(first),adam_second_moment_sum=second,
                adam_second_moment_max=max(float(v['exp_avg_sq'].max()) for v in states),
                negative_second_moment_entries=sum(int((v['exp_avg_sq']<0).sum()) for v in states),initialized_parameters=state['parameters']['initialized_trainable_parameters']))
            del state,states,tensors
        stage_start=5000 if condition=='WS p=0' else 0
        stage_rows=h[stage_start:];elapsed=(path/'completion.json').stat().st_mtime-(path/'initialization.json').stat().st_mtime
        logged=sum(float(r['update_seconds'])+float(r['validation_seconds']) for r in h)
        recent=sum(float(r['update_seconds'])+float(r['validation_seconds']) for r in h[-5000:])
        costs[condition]=dict(logged_15000_update_validation_seconds=logged,
            logged_30000_projection_seconds=logged*2,recent_5000_based_30000_seconds=recent*6,
            observed_stage_elapsed_seconds=elapsed,observed_stage_updates=len(stage_rows),
            artifact_elapsed_linear_30000_seconds=elapsed/len(stage_rows)*30000,
            warning='Artifact elapsed proxy can include pauses; logged compute excludes CSV rewriting, checkpoint serialization and process startup. Runtime is not a bound.')
    result=dict(training=train,blocks=blocks,generation=generation,optimizer=optimizer,cost=costs,diagnostics=diagnostics,missing=missing,kernel=kernel,
                recommendations=dict(learning_rate='Reconsider constant 0.0005 for long runs',budget='Do not freeze 30000 from this evidence',ready_for_main_experiments=False))
    save('results',result);csvout('training-blocks',blocks);csvout('validation-history',vals);csvout('gradient-spikes-over-1000',spikes);csvout('checkpoint-optimizer',optimizer)
    csvout('generation-summary',[{k:v for k,v in r.items() if not isinstance(v,(dict,list))} for r in generation]);csvout('community-records',communities);csvout('per-graph-saved-statistics',samples)
    # Complete curves; raw traces plus trailing 500-step means.
    fig,axes=plt.subplots(2,3,figsize=(15,7))
    for i,(condition,h) in enumerate(histories.items()):
        x=np.arange(1,15001);loss=np.array([float(r['train_loss']) for r in h]);g=[float(r['gradient_norm_pre_clip']) for r in h];v=[r for r in vals if r['condition']==condition]
        axes[i,0].plot(x,loss,lw=.25,alpha=.18);axes[i,0].plot(x[499:],np.convolve(loss,np.ones(500)/500,'valid'),label='500-update mean')
        axes[i,0].set(title=condition+' training',ylabel='Training objective')
        axes[i,1].plot([r['step'] for r in v],[r['calibrated_loss'] for r in v],marker='o',ms=2);axes[i,1].set(title=condition+' calibrated validation',ylabel='Validation objective')
        axes[i,2].plot(x,g,lw=.4);axes[i,2].set(yscale='log',title=condition+' gradient norm',ylabel='Pre-clipping L2 norm')
        for ax in axes[i]:
            for s in STEPS:ax.axvline(s,color='gray',ls=':',lw=.8)
            ax.set_xlabel('Optimizer updates');ax.grid(alpha=.2)
    plot(fig,'learning-dynamics')
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for i,(condition,h) in enumerate(histories.items()):
        for ax,metric,title,ref in zip(axes[i],['degree_mmd2','clustering_mmd2','nodes_w1'],['Degree PSD MMD²','Clustering PSD MMD²','Node-count W1'],[0,0,0]):
            rows=[r for r in generation if r['condition']==condition];ax.plot([r['step'] for r in rows],[r[metric] for r in rows],marker='o');ax.axhline(ref,color='black',ls=':');ax.set(title=condition+': '+title,xlabel='Optimizer updates');ax.grid(alpha=.2)
    plot(fig,'quality-trajectories')
    fig,axes=plt.subplots(2,4,figsize=(15,7))
    for i,condition in enumerate(histories):
        rows=[r for r in generation if r['condition']==condition]
        for ax,name in zip(axes[i],['nodes','density','mean_clustering','triangles']):
            ax.plot([r['step'] for r in rows],[r[name+'_mean'] for r in rows],marker='o',label='Generated mean');ax.axhline(rows[0][name+'_reference_mean'],color='black',ls='--',label='Validation mean');ax.set(title=condition+': '+name,xlabel='Optimizer updates');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7);plot(fig,'generated-reference-means')
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for i,condition in enumerate(histories):
        # Empirical CDFs show all support, including IMDB long tails.
        path=paths[condition];refs=read(path/'community-references.json')['splits']['validation']
        reference_nodes=[r['nodes'] for r in refs['graphs']];reference_sizes=[v for r in refs['graphs'] for v in r['community_sizes']]
        for step in STEPS:
            p=[r for r in samples if r['condition']==condition and r['step']==step];c=[r['nodes'] for r in communities if r['condition']==condition and r['step']==step]
            for ax,a in zip(axes[i],[[r['nodes'] for r in p],c]):
                a=np.sort(a);ax.step(a,np.arange(1,len(a)+1)/len(a),where='post',label=f'{step:,}',color=COLORS[step])
        for ax,a,title in zip(axes[i],[reference_nodes,reference_sizes],['Graph size','Community size (pooled)']):
            a=np.sort(a);ax.step(a,np.arange(1,len(a)+1)/len(a),where='post',color='black',ls='--',label='Validation');ax.set(title=condition+': '+title,xlabel='Nodes',ylabel='Empirical cumulative fraction');ax.legend(fontsize=7);ax.grid(alpha=.2)
    plot(fig,'size-distributions')
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for i,condition in enumerate(histories):
        rows=[r for r in generation if r['condition']==condition]
        ax=axes[i,0]
        for k,label in [('binary_edges_mean','Binary edges'),('weighted_mass_mean','Weighted mass'),('requested_mass_mean','Requested mass')]:ax.plot(STEPS,[r[k] for r in rows],marker='o',label=label)
        ax.set(title=condition+': edges / mass',xlabel='Optimizer updates');ax.legend(fontsize=7);ax.grid(alpha=.2)
        ax=axes[i,1];ax.plot(STEPS,[r['hierarchy_valid']/60 for r in rows],marker='o',label='Weighted hierarchy validity');ax.plot(STEPS,[r['connectivity'] for r in rows],marker='s',ls='--',label='Connectivity');ax.set(title=condition+': validity',xlabel='Optimizer updates',ylim=(.8,1.02));ax.legend(fontsize=7);ax.grid(alpha=.2)
    plot(fig,'weights-validity')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,(condition,h) in zip(axes,histories.items()):
        for lo,hi in [(1,5000),(5001,10000),(10001,15000)]:
            a=np.sort([float(r['gradient_norm_pre_clip']) for r in h[lo-1:hi]]);ax.plot(a,np.arange(1,len(a)+1)/len(a),label=f'{lo:,}–{hi:,}')
        ax.set(xscale='log',title=condition+' gradients by block',xlabel='Gradient L2 norm',ylabel='Empirical cumulative fraction');ax.legend(fontsize=7);ax.grid(alpha=.2)
    plot(fig,'gradient-block-distributions')
    (HERE/'generation-table.md').write_text(md(['Dataset','Step','Degree MMD²','Clustering MMD²','Nodes / W1','Density','Clustering','Triangles','Hierarchy valid','Classes'],[[r['condition'],r['step'],f'{r["degree_mmd2"]:.5f}',f'{r["clustering_mmd2"]:.5f}',f'{r["nodes_mean"]:.2f} / {r["nodes_w1"]:.2f}',f'{r["density_mean"]:.4f}',f'{r["mean_clustering_mean"]:.4f}',f'{r["triangles_mean"]:.2f}',f'{r["hierarchy_valid"]}/60',r['topology_classes']] for r in generation]))
    changed=[p for p,h in guard.items() if sha(ROOT/p)!=h];assert not changed
    save('verification',dict(input_files_checked=len(guard),historical_files_changed=changed,
        histories_contiguous_to_15000=True,ws_history_prefix_preserved=True,same_root_draws_across_checkpoints=True,
        all_evaluations_validation_only=True,all_evaluation_artifact_hashes_match=True,missing_artifacts=missing,
        new_optimizer_updates=0,new_generated_graphs=0,new_checkpoint_evaluations=0,model_forwards=0,models_constructed=0,
        checkpoint_states_inspected=6,script_sha256=sha(__file__)))
    print((HERE/'generation-table.md').read_text());print(json.dumps(costs,indent=2))

if __name__=='__main__':main()
