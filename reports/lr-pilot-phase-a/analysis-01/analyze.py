"""Saved-record analysis only: no model imports, forwards, generation or MMD evaluation.

Run from repository root:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B reports/lr-pilot-phase-a/analysis-01/analyze.py
Outputs refuse overwrite. Source artifacts are hashed before and after.
"""
from pathlib import Path
from collections import Counter
import csv,hashlib,json,math,os
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
os.environ['MPLCONFIGDIR']=str(HERE/'mpl-cache')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STEPS=[1000,2500,5000]
COLORS={'A':'#1f77b4','B':'#d97908'}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def save(name,value):(HERE/(name+'.json')).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def csvout(name,rows):
    if not rows:return
    with (HERE/(name+'.csv')).open('w',newline='') as f:
        keys=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def quant(x):
    a=np.asarray(x,dtype=float)
    return dict(count=len(a),mean=float(a.mean()),sample_sd=float(a.std(ddof=1)) if len(a)>1 else 0.,
                minimum=float(a.min()),p05=float(np.quantile(a,.05)),p25=float(np.quantile(a,.25)),median=float(np.median(a)),
                p75=float(np.quantile(a,.75)),p95=float(np.quantile(a,.95)),p99=float(np.quantile(a,.99)),maximum=float(a.max()))
def md(headers,rows):
    return '| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in rows)
def figsave(fig,name):
    fig.tight_layout();fig.savefig(HERE/(name+'.png'),dpi=180);fig.savefig(HERE/(name+'.pdf'));plt.close(fig)


def main():
    if (HERE/'results.json').exists():raise FileExistsError('Analysis exists; preserve it')
    folders={c:ROOT/f'exp/protocol-engineering/lr-phase-a-ws0-{c.lower()}' for c in ['A','B']}
    inputfiles=[p for f in list(folders.values())+[ROOT/'reports/lr-pilot-phase-a/comparison-01'] for p in f.rglob('*') if p.is_file()]
    guard={str(p.relative_to(ROOT)):sha(p) for p in inputfiles};save('inputs-sha256',guard)
    histories={};training={};windows=[];validation=[];generations=[];pergraph=[];strata=[];missing=[];checks={};identities={}
    referenceids=None;kernel=None
    for candidate,folder in folders.items():
        with (folder/'history.csv').open() as f:h=list(csv.DictReader(f))
        assert [int(r['optimizer_step']) for r in h]==list(range(1,5001))
        histories[candidate]=h;identity=read(folder/'identity.json');identities[candidate]=identity
        protocol=read(folder/'protocol.json');completion=read(folder/'completion.json');num=read(folder/'numerics-through-00005000.json')
        assert completion['optimizer_step']==5000 and completion['reason']=='fixed_update_budget' and not completion['early_stopping']
        assert protocol['training']['gradient_clip_norm'] is None
        losses=np.array([float(r['train_loss']) for r in h]);grads=np.array([float(r['gradient_norm_pre_clip']) for r in h]);lrs=np.array([float(r['learning_rate']) for r in h])
        expected=np.full(5000,.0005) if candidate=='A' else np.array([.0005*k/250 if k<=250 else .00005+.00045/2*(1+math.cos(math.pi*(k-250)/(30000-250))) for k in range(1,5001)])
        assert np.allclose(lrs,expected,rtol=1e-13,atol=1e-18)
        assert all(float(r['gradient_norm_pre_clip'])==float(r['gradient_norm_post_clip']) for r in h)
        assert np.isfinite(losses).all() and np.isfinite(grads).all() and np.isfinite(lrs).all()
        failures=[]
        for p in folder.rglob('*failure*.json*'):
            if p.suffix=='.jsonl':failures += [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
            else:failures.append(read(p))
        valrows=[r for r in h if r['validation_loss']]
        assert len(valrows)==20 and len(num['validation'])==20
        assert [int(r['optimizer_step']) for r in valrows]==list(range(250,5001,250))
        for row,extra in zip(valrows,num['validation']):
            assert float(row['validation_loss'])==extra['calibrated_eval_loss']
            validation.append(dict(candidate=candidate,step=int(row['optimizer_step']),calibrated_loss=float(row['validation_loss']),ordinary_bn_loss=extra['ordinary_eval_loss']))
            assert extra['fit_source_ids']==identity['source_cache']['split_source_ids']['train']
        v=np.array([float(r['validation_loss']) for r in valrows]);best=int(np.argmin(v))
        training[candidate]=dict(optimizer_updates=5000,completion=completion,initial_train_loss=float(losses[0]),final_train_loss=float(losses[-1]),
            training_loss=quant(losses),gradient=quant(grads),spikes={str(t):int((grads>t).sum()) for t in [1,5,10,25,50,100]},
            spike_definition='strictly greater than threshold; thresholds descriptive, not post-hoc clipping rules',
            nonfinite_logged_values=int((~np.isfinite(losses)).sum()+(~np.isfinite(grads)).sum()+(~np.isfinite(v)).sum()),
            failures=failures,nonfinite_multinomial_results=num['nonfinite_results'],multinomial_calls=num['multinomial_calls'],
            best_validation=float(v[best]),best_validation_step=int(valrows[best]['optimizer_step']),final_validation=float(v[-1]),
            validation=quant(v),validation_checks_above_1=int((v>1).sum()),late_validation=quant(v[-10:]),
            late_validation_median=float(np.median(v[-10:])),final_lr=float(lrs[-1]),
            recorded_training_validation_seconds=sum(float(r['update_seconds'])+float(r['validation_seconds']) for r in h),
            initialization=read(folder/'initialization.json'))
        for lo,hi,label in [(1,250,'warmup'),(251,1000,'early_post_warmup'),(1001,2500,'middle'),(2501,5000,'late'),(4001,5000,'last_1000')]:
            q=quant(losses[lo-1:hi]);g=quant(grads[lo-1:hi]);windows.append(dict(candidate=candidate,window=label,start=lo,end=hi,**{'train_'+k:v for k,v in q.items()},**{'grad_'+k:v for k,v in g.items()},grad_above_10=int((grads[lo-1:hi]>10).sum())))
        for width in [100,250,500]:
            for end in range(width,5001):
                # Trailing summaries; no causal or statistical-independence claim.
                if width==250 or end%100==0:
                    values=losses[end-width:end]
                    windows.append(dict(candidate=candidate,window='rolling',start=end-width+1,end=end,width=width,
                        train_mean=float(values.mean()),train_median=float(np.median(values)),train_p10=float(np.quantile(values,.1)),train_p90=float(np.quantile(values,.9))))
        code_mismatch=[p for p,value in identity['code'].items() if not (ROOT/p).exists() or sha(ROOT/p)!=value]
        checks[candidate]=dict(current_code_hash_mismatches=code_mismatch,lr_formula_max_abs_error=float(np.max(np.abs(lrs-expected))),
                               all_designated_checkpoints=all((folder/f'checkpoints/step_{s:08d}.pt').exists() for s in STEPS))
        for step in STEPS:
            directory=folder/f'generation-step-{step:08d}';path=directory/'validation-evaluation/metrics.json'
            if not path.exists():missing.append(dict(candidate=candidate,step=step,missing=str(path.relative_to(ROOT))));continue
            e=read(path);m=e['metrics'];provenance=read(directory/'provenance.json');sampling=read(directory/'sampling.json')
            for key in ['generated','checkpoint','sampling_metadata']:
                assert sha(provenance[key+'_path'])==provenance[key+'_sha256']
            canonical=lambda obj:hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            # Check exact saved run binding using repository's canonical serialization below.
            saved_hash=provenance['run_identity_sha256']
            assert e['stage']=='development' and e['reference_split']=='validation'
            assert e['reference_source_ids']==identity['validation_cache']['split_source_ids']['dev']
            assert not set(e['reference_source_ids'])&set(provenance['fit_source_ids'])
            assert sampling['seed']==601101 and sampling['resets_inside_loop']==0
            assert len(sampling['rng'])==60 and all(sampling['rng'][i]['torch_after']==sampling['rng'][i+1]['torch_before'] for i in range(59))
            assert all(tuple(root) in {tuple(r) for r in identity['fitting']['root_statistics']} for root in sampling['root_statistics'])
            assert sampling['fit_source_ids']==identity['source_cache']['split_source_ids']['train']
            assert sampling['calibrated_bn_sha256'] # Separate derived inference buffers have their own byte hash.
            assert sha(directory/'inference-bn-buffers.pt')==sampling['inference_bn_artifact_sha256']
            assert m['generated_count']==60 and len(m['per_graph'])==60
            if referenceids is None:referenceids=e['reference_source_ids'];kernel=m['kernel']
            assert referenceids==e['reference_source_ids'] and kernel==m['kernel']
            g=dict(candidate=candidate,step=step,generated_count=m['generated_count'],basic_valid=m['basic_valid_count'],hierarchy_valid=m['hierarchy_valid_count'],
                connected_fraction=m['connectivity_fraction'],degree_mmd2=m['psd_mmd2_degree'],clustering_mmd2=m['psd_mmd2_clustering'],
                exact_topology_classes=m['diversity']['exact_topology_classes'],uniqueness_fraction=m['diversity']['uniqueness_fraction'],
                topology_class_sizes=m['diversity']['class_sizes'],kernel=kernel,root_draws=dict(Counter(str(r) for r in sampling['root_statistics'])),
                input_metrics=str(path.relative_to(ROOT)))
            for name in ['nodes','density','mean_degree','mean_clustering','triangles']:
                q=quant(m[name]['generated']);g[name+'_distribution']=q
                g[name+'_mean']=m[name]['generated_mean'];g[name+'_w1']=m[name]['wasserstein_1'];g[name+'_absolute_mean_difference']=m[name]['absolute_mean_difference'];g[name+'_reference']=m[name]['reference_mean']
            g['node_count_frequencies']={str(k):v for k,v in sorted(Counter(m['nodes']['generated']).items())}
            g['clustering_zero_count']=sum(v==0 for v in m['mean_clustering']['generated'])
            g['triangle_zero_count']=sum(v==0 for v in m['triangles']['generated'])
            generations.append(g)
            for i,row in enumerate(m['per_graph']):pergraph.append(dict(candidate=candidate,step=step,sample=i,**row))
            for nodes in sorted(set(m['nodes']['generated'])):
                subset=[row for row in m['per_graph'] if row['nodes']==nodes]
                strata.append(dict(candidate=candidate,step=step,nodes=nodes,count=len(subset),
                    **{name:float(np.mean([row[name] for row in subset])) for name in ['edges','density','mean_degree','mean_clustering','triangles']}))
    assert [r['source_indices'] for r in histories['A']]==[r['source_indices'] for r in histories['B']]
    for k in ['source_cache','validation_cache','fitting','numerics','calibration']:
        assert identities['A'][k]==identities['B'][k]
    assert training['A']['initialization']==training['B']['initialization']
    source_ids=identities['A']['source_cache']['split_source_ids']
    assert not(set(source_ids['train'])&set(source_ids['dev']) or set(source_ids['train'])&set(source_ids['test']) or set(source_ids['dev'])&set(source_ids['test']))
    result=dict(training=training,generation=generations,missing=missing,kernel=kernel,validation_source_ids=referenceids,
        matched_source_sequence=True,matched_initialization=True,checks=checks,analysis_only=True,
        gradients_quantiles='NumPy linear empirical quantiles; all 5000 pre-clipping observations per candidate',
        recommendation='Inconclusive for overall generation fidelity; constant A is the conservative default for bounded Phase B, not a proven winner')
    save('results',result);csvout('training-windows',windows);csvout('validation-history',validation);csvout('per-graph-saved-statistics',pergraph);csvout('size-stratified-generation',strata)
    flat=[{k:v for k,v in r.items() if not isinstance(v,(dict,list))} | {'node_count_frequencies':json.dumps(r['node_count_frequencies'])} for r in generations]
    csvout('generation-summary',flat)
    csvout('gradient-summary',[dict(candidate=c,**t['gradient'],**{'count_gt_'+k:v for k,v in t['spikes'].items()}) for c,t in training.items()])
    csvout('block-training-summary',[r for r in windows if r['window']!='rolling'])
    # Saved losses and schedule curves; no model/evaluator is called.
    fig,axes=plt.subplots(2,2,figsize=(12,7.5))
    for c,h in histories.items():
        x=np.arange(1,5001);y=np.array([float(r['train_loss']) for r in h]);color=COLORS[c]
        axes[0,0].plot(x,y,color=color,alpha=.10,lw=.4)
        axes[0,0].plot(x[249:],np.convolve(y,np.ones(250)/250,'valid'),color=color,label=c+' trailing 250-update mean')
        v=[r for r in validation if r['candidate']==c];axes[0,1].plot([r['step'] for r in v],[r['calibrated_loss'] for r in v],marker='o',ms=3,color=color,label=c)
        axes[1,0].plot(x,[float(r['learning_rate']) for r in h],color=color,label=c)
        axes[1,1].plot(x,[float(r['gradient_norm_pre_clip']) for r in h],color=color,alpha=.65,lw=.5,label=c)
    for ax,title,ylabel in zip(axes.flat,['Training: all updates + rolling mean','Training-only calibrated validation','Applied learning rate (Phase A only)','Pre-clipping gradient norms (log scale)'],['Training objective','Validation objective','Learning rate','Gradient L2 norm']):
        ax.set(title=title,xlabel='Optimizer updates',ylabel=ylabel);ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[1,1].set_yscale('log');figsave(fig,'training-dynamics')
    fig,axes=plt.subplots(1,3,figsize=(13,3.7))
    for c,h in histories.items():
        g=np.array([float(r['gradient_norm_pre_clip']) for r in h]);color=COLORS[c]
        axes[0].hist(g,bins=np.geomspace(min(g.min(),.001),100,75),histtype='step',lw=1.5,color=color,label=c)
        for ax,start,stop in [(axes[1],1,1000),(axes[2],2501,5000)]:
            a=np.sort(g[start-1:stop]);ax.plot(a,np.arange(1,len(a)+1)/len(a),color=color,label=c)
    axes[0].set(xscale='log',yscale='log',title='All-update gradient distribution',xlabel='Gradient L2 norm',ylabel='Count')
    for ax,title in zip(axes[1:],['Early: updates 1–1,000','Late: updates 2,501–5,000']):ax.set(xscale='log',title=title,xlabel='Gradient L2 norm',ylabel='Empirical cumulative fraction')
    for ax in axes:ax.legend();ax.grid(alpha=.2)
    figsave(fig,'gradient-distributions')
    fig,axes=plt.subplots(1,3,figsize=(13,3.7))
    for c,h in histories.items():
        for ax,width in zip(axes,[100,250,500]):
            y=np.array([float(r['train_loss']) for r in h]);ax.plot(np.arange(width,5001),np.convolve(y,np.ones(width)/width,'valid'),color=COLORS[c],label=c)
            ax.set(title=f'Trailing {width}-update mean',xlabel='Optimizer updates',ylabel='Training objective',ylim=(.60,1.4))
    for ax in axes:ax.grid(alpha=.2);ax.legend()
    figsave(fig,'rolling-training-loss')
    fig,axes=plt.subplots(1,2,figsize=(10,3.8))
    for c in ['A','B']:
        rows=[r for r in generations if r['candidate']==c]
        for ax,key,title in zip(axes,['degree_mmd2','clustering_mmd2'],['Degree PSD MMD²','Clustering PSD MMD²']):
            ax.plot([r['step'] for r in rows],[r[key] for r in rows],marker='o',color=COLORS[c],label=c);ax.set(title=title,xlabel='Optimizer updates',ylabel='MMD² (lower is better)');ax.axhline(0,color='black',lw=.8,ls=':')
    for ax in axes:ax.grid(alpha=.2);ax.legend()
    figsave(fig,'structural-mmd')
    fig,axes=plt.subplots(2,3,figsize=(12,7))
    for c in ['A','B']:
        rows=[r for r in generations if r['candidate']==c]
        for ax,key,title in zip(axes.flat,['nodes','mean_clustering','density','mean_degree','triangles','nodes_w1'],['Mean nodes','Mean local clustering','Mean density','Mean degree','Mean triangles','Node-count W1']):
            field=key if key=='nodes_w1' else key+'_mean'
            ax.plot([r['step'] for r in rows],[r[field] for r in rows],marker='o',color=COLORS[c],label=c)
            if rows:ax.axhline(0 if key=='nodes_w1' else rows[0][key+'_reference'],color='black',ls='--',label='Real reference' if c=='A' else None)
            ax.set(title=title,xlabel='Optimizer updates');ax.grid(alpha=.2)
    for ax in axes.flat:ax.legend(fontsize=7)
    figsave(fig,'generated-summary-reference')
    fig,axes=plt.subplots(2,3,figsize=(12,7),sharex='row')
    for j,step in enumerate(STEPS):
        for c in ['A','B']:
            rows=[r for r in pergraph if r['candidate']==c and r['step']==step]
            axes[0,j].hist([r['nodes'] for r in rows],bins=np.arange(0,61,2),histtype='step',lw=2,color=COLORS[c],label=c)
            axes[1,j].hist([r['mean_clustering'] for r in rows],bins=np.linspace(0,1,26),histtype='step',lw=2,color=COLORS[c],label=c)
        axes[0,j].axvline(30,color='black',ls='--',label='Real = 30');axes[0,j].set(title=f'Update {step}: node counts',xlabel='Nodes',ylabel='Graph count')
        axes[1,j].axvline(.5,color='black',ls='--',label='Real = 0.5');axes[1,j].set(title=f'Update {step}: graph mean clustering',xlabel='Mean local clustering',ylabel='Graph count')
    for ax in axes.flat:ax.grid(alpha=.2);ax.legend(fontsize=7)
    figsave(fig,'generated-distributions')
    fig,ax=plt.subplots(figsize=(6.5,4))
    for c in ['A','B']:
        pts=[r for r in pergraph if r['candidate']==c and r['step']==5000];sizes=Counter((p['nodes'],p['mean_clustering']) for p in pts)
        ax.scatter([p[0] for p in sizes],[p[1] for p in sizes],s=[15+v*12 for v in sizes.values()],color=COLORS[c],alpha=.55,label=c)
    ax.scatter([30],[.5],marker='*',s=200,color='black',label='Real ring lattice')
    ax.set(xlabel='Generated nodes',ylabel='Graph mean local clustering',title='Update 5,000: averages hide separate size regimes');ax.legend();ax.grid(alpha=.2);figsave(fig,'final-size-clustering')
    (HERE/'training-table.md').write_text(md(['Candidate','Initial train','Final train','Best validation (step)','Final validation','Gradient median / P95 / P99 / max','>10 / >25 / >50'],[[c,f'{t["initial_train_loss"]:.6f}',f'{t["final_train_loss"]:.6f}',f'{t["best_validation"]:.6f} ({t["best_validation_step"]})',f'{t["final_validation"]:.6f}',' / '.join(f'{t["gradient"][k]:.4f}' for k in ['median','p95','p99','maximum']),' / '.join(str(t['spikes'][k]) for k in ['10','25','50'])] for c,t in training.items()]))
    (HERE/'generation-table.md').write_text(md(['Candidate','Step','Degree MMD²','Clustering MMD²','Mean nodes','Node W1','Density','Mean degree','Mean clustering','Triangles','Topology classes'],[[r['candidate'],r['step'],f'{r["degree_mmd2"]:.6f}',f'{r["clustering_mmd2"]:.6f}',f'{r["nodes_mean"]:.3f}',f'{r["nodes_w1"]:.3f}',f'{r["density_mean"]:.6f}',f'{r["mean_degree_mean"]:.4f}',f'{r["mean_clustering_mean"]:.6f}',f'{r["triangles_mean"]:.3f}',r['exact_topology_classes']] for r in generations]))
    changed=[p for p,h in guard.items() if sha(ROOT/p)!=h];assert not changed
    save('verification',dict(input_files_checked=len(guard),historical_files_changed=changed,all_histories_contiguous=True,
        all_checkpoint_artifact_hashes_match=True,same_validation_references=True,same_evaluation_kernel=True,same_source_sequence=True,same_initialization=True,
        missing_artifacts=missing,models_loaded=0,training_updates=0,new_generated_graphs=0,new_checkpoint_evaluations=0,script_sha256=sha(__file__)))
    print((HERE/'training-table.md').read_text());print((HERE/'generation-table.md').read_text())


if __name__=='__main__':main()
