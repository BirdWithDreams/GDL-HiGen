"""Final decision from existing scalar records only. No model/evaluator imports.

Copies three existing figure pairs; draws distribution/secondary plots from
saved statistics. Refuses overwrite and verifies all source files unchanged.
"""
from pathlib import Path
from collections import Counter
import csv,hashlib,json,os,shutil
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
os.environ['MPLCONFIGDIR']=str(HERE/'mpl-cache')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
COMPARISON=ROOT/'reports/final-lr-comparison/comparison-01'
LABELS=['baseline_5e-4','lower_1e-4'];LR={'baseline_5e-4':.0005,'lower_1e-4':.0001}
COLORS={'baseline_5e-4':'#2869a6','lower_1e-4':'#d87815'}


def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,data):(HERE/(name+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def csvout(name,rows):
    if not rows:return
    with (HERE/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def describe(a):
    a=np.array(a,dtype=float);assert len(a)>0 and np.isfinite(a).all()
    return dict(count=len(a),mean=float(a.mean()),median=float(np.median(a)),p95=float(np.quantile(a,.95)),p99=float(np.quantile(a,.99)),maximum=float(a.max()))
def table(headers,rows):return '| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+''.join('| '+' | '.join(map(str,row))+' |\n' for row in rows)
def figsave(fig,name):
    fig.tight_layout();fig.savefig(HERE/(name+'.png'),dpi=175);fig.savefig(HERE/(name+'.pdf'));plt.close(fig)


def main():
    if (HERE/'results.json').exists():raise FileExistsError('Preserve completed final analysis')
    data=load(COMPARISON/'comparison.json');inputs=[p for p in COMPARISON.rglob('*') if p.is_file() and 'mpl-cache' not in str(p)]
    for cases in data.values():
        for label in LABELS:inputs.extend(p for p in Path(cases[label]['run']).rglob('*') if p.is_file())
    inputs += [ROOT/'reports/development-phase-b/analysis-01/REPORT.md',ROOT/'reports/numerical-stability-v2/REPORT.md']
    for cases in data.values():
        for label in LABELS:
            for row in cases[label]['checkpoints']:
                directory=Path(row['metrics_path']).parents[1]
                inputs.extend(p for p in directory.rglob('*') if p.is_file())
    guard={str(p.relative_to(ROOT)):sha(p) for p in inputs};save('inputs-sha256',guard)
    old_hashes=load(COMPARISON/'input-record-hashes.json')
    assert all(sha(ROOT/p)==h for p,h in old_hashes.items())
    training=[];blocks=[];generation=[];graphs=[];communities=[];valhistory=[];sources={};checks={}
    for condition,cases in data.items():
        assert cases['matched_initial_weights']
        source=None;roots=None;kernel=None;sequences=[];initial=[]
        for label in LABELS:
            case=cases[label];folder=Path(case['run']);identity=load(folder/'identity.json');protocol=load(folder/'protocol.json')
            assert case['status']=='fixed_update_budget' and load(folder/'completion.json')['optimizer_step']==15000
            assert protocol['training']['lr']==LR[label] and protocol['training']['max_updates']==15000
            assert protocol['training']['gradient_clip_norm'] is None and protocol['training']['schedule']=={'name':'constant','horizon_updates':30000}
            initial.append(load(folder/'initialization.json')['materialized_before_updates']['initialized_parameter_sha256'])
            with (folder/'history.csv').open() as f:h=list(csv.DictReader(f))
            assert [int(r['optimizer_step']) for r in h]==list(range(1,15001));assert all(float(r['learning_rate'])==LR[label] for r in h)
            assert all(float(r['gradient_norm_pre_clip'])==float(r['gradient_norm_post_clip']) for r in h)
            sequences.append([r['source_indices'] for r in h]);v=[r for r in h if r['validation_loss']]
            assert len(v)==60
            val=[float(r['validation_loss']) for r in v];best=int(np.argmin(val));grad=[float(r['gradient_norm_pre_clip']) for r in h]
            train=dict(condition=condition,lr=LR[label],updates=15000,initial_training_loss=float(h[0]['train_loss']),final_training_loss=float(h[-1]['train_loss']),
                best_validation=min(val),best_validation_step=int(v[best]['optimizer_step']),final_validation=val[-1],
                validation_mean=float(np.mean(val)),validation_median=float(np.median(val)),
                numerical_failure_count=case['numerical_failure_count'],recorded_nonfinite_multinomial_results=case['recorded_nonfinite_multinomial_results'],
                **{'gradient_'+k:value for k,value in describe(grad).items()},
                **{'count_gt_'+str(t):sum(x>t for x in grad) for t in [10,100,1000,10000,100000]})
            assert train['numerical_failure_count']==train['recorded_nonfinite_multinomial_results']==0
            training.append(train)
            for r in v:valhistory.append(dict(condition=condition,lr=LR[label],step=int(r['optimizer_step']),loss=float(r['validation_loss'])))
            for lo,hi in [(1,5000),(5001,10000),(10001,15000)]:
                rows=h[lo-1:hi];vv=[float(r['validation_loss']) for r in rows if r['validation_loss']]
                blocks.append(dict(condition=condition,lr=LR[label],start=lo,end=hi,mean_training_loss=float(np.mean([float(r['train_loss']) for r in rows])),
                    validation_mean=float(np.mean(vv)),validation_median=float(np.median(vv)),
                    **{'gradient_'+k:value for k,value in describe([float(r['gradient_norm_pre_clip']) for r in rows]).items()}))
            refs=load(folder/'community-references.json');sources[(condition,label)]=refs
            signature={k:identity[k] for k in ['source_cache','validation_cache','fitting','numerics','calibration']}
            if source is None:source=signature
            assert source==signature
            assert len(case['checkpoints'])==3
            for row in case['checkpoints']:
                assert row['evaluation_exists'] and row['checkpoint_exists'];step=row['step'];metrics=Path(row['metrics_path']);evaluation=load(metrics);m=evaluation['metrics']
                directory=metrics.parents[1];provenance=load(directory/'provenance.json');sampling=load(directory/'sampling.json')
                assert evaluation['stage']=='development' and evaluation['reference_split']=='validation'
                assert evaluation['reference_source_ids']==identity['validation_cache']['split_source_ids']['dev']
                assert evaluation['sample_provenance']==provenance and evaluation['sample_provenance_sha256']==sha(directory/'provenance.json')
                for key in ['checkpoint','generated','sampling_metadata']:assert sha(provenance[key+'_path'])==provenance[key+'_sha256']
                if kernel is None:kernel=m['kernel']
                if roots is None:roots=sampling['root_statistics']
                assert kernel==m['kernel'] and roots==sampling['root_statistics']
                assert sampling['seed']==601101 and sampling['resets_inside_loop']==0
                assert all(sampling['rng'][i]['torch_after']==sampling['rng'][i+1]['torch_before'] for i in range(59))
                assert m['generated_count']==len(m['per_graph'])==60
                for key in ['degree','clustering']:assert m['psd_mmd2_'+key]==row['psd_mmd2_'+key]
                file=folder/f'generation-step-{step:08d}/community-diagnostics.json'
                if row.get('inherited_evaluation'):file=folder/f'inherited-evaluations/communities_{step:08d}.json'
                cr=load(file);assert not cr['summary']['errors']
                sizes=[r['nodes'] for r in cr['communities']]
                for r in cr['communities']:communities.append(dict(condition=condition,lr=LR[label],step=step,**r))
                deficits=[r[2]-w['weighted_mass'] for r,w in zip(roots,m['weight_diagnostics'])]
                fail_ids=[i for i,v in enumerate(deficits) if abs(v)>1e-7]
                for i,r in enumerate(m['per_graph']):graphs.append(dict(condition=condition,lr=LR[label],step=step,sample=i,requested_nodes=roots[i][1],requested_mass=roots[i][2],
                    root_mass_deficit=deficits[i],hierarchy_valid=m['validity'][i]['hierarchy_valid'],**r))
                record=dict(condition=condition,lr=LR[label],step=step,degree_mmd2=m['psd_mmd2_degree'],clustering_mmd2=m['psd_mmd2_clustering'],
                    node_w1=m['nodes']['wasserstein_1'],mean_nodes=m['nodes']['generated_mean'],node_frequencies=dict(Counter(str(n) for n in m['nodes']['generated'])),
                    density=m['density']['generated_mean'],density_w1=m['density']['wasserstein_1'],mean_degree=m['mean_degree']['generated_mean'],
                    clustering=m['mean_clustering']['generated_mean'],clustering_w1=m['mean_clustering']['wasserstein_1'],triangles=m['triangles']['generated_mean'],triangles_w1=m['triangles']['wasserstein_1'],
                    binary_edges=float(np.mean([w['binary_edges'] for w in m['weight_diagnostics']])),weighted_mass=float(np.mean([w['weighted_mass'] for w in m['weight_diagnostics']])),
                    requested_mass=float(np.mean([r[2] for r in roots])),mean_root_mass_deficit=float(np.mean(deficits)),root_mass_mismatch_graphs=len(fail_ids),
                    maximum_edge_weight=max(w['maximum_weight'] for w in m['weight_diagnostics']),
                    hierarchy_valid=m['hierarchy_valid_count'],basic_valid=m['basic_valid_count'],connectivity=m['connectivity_fraction'],classes=m['diversity']['exact_topology_classes'],
                    community_frequencies=cr['summary']['community_size_frequencies'],community_size_mean=float(np.mean(sizes)),community_size_median=float(np.median(sizes)),
                    community_size_max=max(sizes),underfilled_communities=row['underfilled_communities'],unspent_internal_mass=row['unspent_internal_mass'],communities_at_cap=row['communities_at_cap'],
                    reference={name:m[name]['reference_mean'] for name in ['nodes','density','mean_degree','mean_clustering','triangles']})
                generation.append(record)
        assert initial[0]==initial[1] and sequences[0]==sequences[1]
        checks[condition]=dict(matched_initial_weights=True,matched_source_order=True,matched_training_cache_and_fitting=True,matched_references_kernel_and_root_requests=True)
    result=dict(training=training,blocks=blocks,generation=generation,controls=checks,
        decision=dict(learning_rate=.0001,schedule='constant',optimizer_updates=15000,freeze_protocol=True,
            budget_rationale='Common observed stable exposure ceiling, not evidence of fidelity optimality or convergence; no support for extrapolating to 30000',
            primary_checkpoint=15000,secondary_diagnostic_checkpoints=[5000,10000],further_lr_search_recommended=False))
    save('results',result);save('decision',result['decision']);csvout('training-summary',training);csvout('training-blocks',blocks);csvout('validation-history',valhistory)
    csvout('generation-summary',[{k:v for k,v in r.items() if not isinstance(v,dict)} for r in generation]);csvout('saved-community-records',communities);csvout('saved-per-graph-statistics',graphs)
    deltas=[]
    for condition in data:
        for step in [5000,10000,15000]:
            old,new=[next(r for r in generation if r['condition']==condition and r['step']==step and r['lr']==lr) for lr in [.0005,.0001]]
            deltas.append(dict(condition=condition,step=step,**{k+'_lower_minus_baseline':new[k]-old[k] for k in ['degree_mmd2','clustering_mmd2','node_w1','density_w1','triangles_w1','hierarchy_valid','mean_root_mass_deficit']}))
    csvout('paired-checkpoint-deltas',deltas)
    for name in ['learning-comparison','gradient-distributions','structural-comparison']:
        for suffix in ['.png','.pdf']:shutil.copyfile(COMPARISON/(name+suffix),HERE/(name+suffix))
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for i,condition in enumerate(data):
        for label in LABELS:
            lr=LR[label];g=[r for r in graphs if r['condition']==condition and r['lr']==lr and r['step']==15000]
            cs=[r['nodes'] for r in communities if r['condition']==condition and r['lr']==lr and r['step']==15000]
            for ax,values in zip(axes[i],[[r['nodes'] for r in g],cs]):
                a=np.sort(values);ax.step(a,np.arange(1,len(a)+1)/len(a),where='post',label=str(lr),color=COLORS[label])
        refs=sources[(condition,LABELS[0])]['splits']['validation']['graphs']
        for ax,a,title in zip(axes[i],[[r['nodes'] for r in refs],[n for r in refs for n in r['community_sizes']]],['Graph size','Pooled community size']):
            a=np.sort(a);ax.step(a,np.arange(1,len(a)+1)/len(a),where='post',color='black',ls='--',label='Validation')
            ax.set(title=condition+': '+title+' at 15,000',xlabel='Nodes',ylabel='Empirical cumulative fraction');ax.grid(alpha=.2);ax.legend(fontsize=7)
    figsave(fig,'final-size-distributions')
    fig,axes=plt.subplots(2,4,figsize=(15,7))
    for i,condition in enumerate(data):
        for label in LABELS:
            rows=[r for r in generation if r['condition']==condition and r['lr']==LR[label]]
            for ax,key in zip(axes[i],['density','triangles','hierarchy_valid','mean_root_mass_deficit']):
                ax.plot([r['step'] for r in rows],[r[key]/60 if key=='hierarchy_valid' else r[key] for r in rows],marker='o',label=str(LR[label]),color=COLORS[label])
        ref=next(r['reference'] for r in generation if r['condition']==condition)
        for ax,key,title in zip(axes[i],['density','triangles','hierarchy_valid','mean_root_mass_deficit'],['Density','Triangles','Hierarchy validity','Root budget shortfall']):
            target=1 if key=='hierarchy_valid' else 0 if key=='mean_root_mass_deficit' else ref[key]
            ax.axhline(target,color='black',ls='--');ax.set_title(condition+': '+title,fontsize=10);ax.set_xlabel('Optimizer updates');ax.grid(alpha=.2);ax.legend(fontsize=7)
            if key=='hierarchy_valid':ax.set_ylim(.75,1.02)
            if key=='mean_root_mass_deficit':ax.set_ylim(0,1 if condition=='WS p=0' else max(r[key] for r in generation if r['condition']==condition)*1.1)
    figsave(fig,'secondary-quality')
    (HERE/'primary-table.md').write_text(table(['Dataset','LR','Update','Degree MMD²','Clustering MMD²','Node W1','Hierarchy valid'],[[r['condition'],r['lr'],r['step'],f'{r["degree_mmd2"]:.5f}',f'{r["clustering_mmd2"]:.5f}',f'{r["node_w1"]:.2f}',f'{r["hierarchy_valid"]}/60'] for r in generation]))
    changed=[p for p,h in guard.items() if sha(ROOT/p)!=h];assert not changed
    save('verification',dict(input_files_checked=len(guard),historical_files_changed=changed,all_four_runs_completed=True,all_twelve_evaluations_present=True,
        topology_samples_retained=720,all_development_only=True,model_forwards=0,models_loaded=0,new_training_updates=0,new_generated_graphs=0,new_evaluations=0,
        reused_figure_pairs=3,new_saved_record_figure_pairs=2,script_sha256=sha(__file__)))
    print((HERE/'primary-table.md').read_text())

if __name__=='__main__':main()
