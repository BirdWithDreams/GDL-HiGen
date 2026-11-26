"""Saved-record-only comparison of constant Adam 5e-4 versus 1e-4.

No model/Torch/decoder/evaluator imports. Only saved histories/metrics are read.
"""
import argparse,csv,json,hashlib,os
from pathlib import Path
from collections import Counter
import numpy as np
from scripts.compare_phase_b import read_run
ROOT=Path(__file__).resolve().parents[1]
DEFAULTS={
 'WS p=0':('exp/protocol-engineering/phase-b-ws0-a','exp/protocol-engineering/final-lr-ws0-1e-4'),
 'IMDB A':('exp/protocol-engineering/phase-b-imdb-a','exp/protocol-engineering/final-lr-imdb-a-1e-4')}


def describe(values):
    a=np.asarray(values,dtype=float)
    if not len(a):return None
    bad=int((~np.isfinite(a)).sum())
    if bad:return dict(nonfinite_values=bad,statistics_unavailable=True)
    return dict(count=len(a),mean=float(a.mean()),median=float(np.median(a)),p95=float(np.quantile(a,.95)),p99=float(np.quantile(a,.99)),maximum=float(a.max()))


def history(path):
    file=path/'history.csv'
    if not file.exists():return []
    with file.open() as f:return list(csv.DictReader(f))


def summarize_training(rows):
    result={'updates':len(rows),'blocks':[]}
    for name,key in [('loss','train_loss'),('gradients','gradient_norm_pre_clip'),('validation','validation_loss')]:
        result[name]=describe([float(r[key]) for r in rows if r.get(key) not in ['',None]])
    result['spikes']={str(t):sum(float(r['gradient_norm_pre_clip'])>t for r in rows) for t in [10,100,1000,10000,100000]}
    for start,end in [(1,5000),(5001,10000),(10001,15000)]:
        sub=[r for r in rows if start<=int(r['optimizer_step'])<=end]
        if sub:result['blocks'].append(dict(start=start,end=end,observed_updates=len(sub),loss=describe([float(r['train_loss']) for r in sub]),gradient=describe([float(r['gradient_norm_pre_clip']) for r in sub])))
    return result


def augment(path,record):
    for row in record['checkpoints']:
        if not row['evaluation_exists']:continue
        file=Path(row['metrics_path']);evaluation=json.loads(file.read_text())
        directory=file.parents[1];provenance_file=directory/'provenance.json'
        provenance=json.loads(provenance_file.read_text())
        digest=lambda file:hashlib.sha256(Path(file).read_bytes()).hexdigest()
        if evaluation['sample_provenance']!=provenance or digest(provenance_file)!=evaluation['sample_provenance_sha256']:raise ValueError('Evaluation provenance changed')
        row['verified_artifact_hashes']={}
        for kind in ['checkpoint','generated','sampling_metadata']:
            file=Path(provenance[kind+'_path']);value=digest(file)
            if value!=provenance[kind+'_sha256']:raise ValueError('Recorded artifact changed: '+kind)
            row['verified_artifact_hashes'][str(file.relative_to(ROOT))]=value
        row['kernel']=evaluation['metrics']['kernel']
        sampling=json.loads((directory/'sampling.json').read_text())
        row['sampling_seed']=sampling['seed'];row['root_statistics']=sampling['root_statistics']
        if sampling['resets_inside_loop']!=0:raise ValueError('Per-sample RNG reset')
        cs=path/f'generation-step-{row["step"]:08d}/community-diagnostics.json'
        if row.get('inherited_evaluation'):cs=path/f'inherited-evaluations/communities_{row["step"]:08d}.json'
        if cs.exists():
            saved=json.loads(cs.read_text());parts=saved['communities'];ok=[r for r in parts if r.get('error') is None]
            errors=[r for r in parts if r.get('error') is not None]
            row['community_errors']=errors
            row['underfilled_communities']=None if errors else sum(p['weighted_internal_mass']<p['parent_internal_budget']-1e-7 for p in ok)
            row['unspent_internal_mass']=None if errors else sum(p['parent_internal_budget']-p['weighted_internal_mass'] for p in ok)
            identity=json.loads((path/'identity.json').read_text());cap=identity['resolved_model']['model']['max_num_nodes'][1]
            row['community_loop_cap']=cap;row['communities_at_cap']=None if errors else sum(p['nodes']==cap for p in ok)
        # Retain all saved leaf statistics, including hierarchy-invalid samples.
        row['saved_per_graph']=evaluation['metrics'].get('per_graph',[])
    return record


def compare_pair(baseline,new):
    pairs=[]
    for aa,bb in zip(baseline['checkpoints'],new['checkpoints']):
        if not aa['evaluation_exists'] or not bb['evaluation_exists']:continue
        for k in ['reference_source_ids','kernel','sampling_seed','root_statistics']:
            if aa[k]!=bb[k]:raise ValueError('Unmatched saved evaluation '+k)
        fields=['psd_mmd2_degree','psd_mmd2_clustering','nodes_w1','density_w1','mean_clustering_w1','triangles_w1','hierarchy_valid_count','connectivity_fraction','underfilled_communities']
        pairs.append(dict(step=aa['step'],**{k+'_lower_minus_baseline':bb[k]-aa[k] for k in fields if aa.get(k) is not None and bb.get(k) is not None}))
    return pairs


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);a=p.parse_args()
    out=Path(a.output);out=out.resolve() if out.is_absolute() else (ROOT/out).resolve()
    if not out.is_relative_to(ROOT/'reports/final-lr-comparison') or out==ROOT/'reports/final-lr-comparison':raise ValueError('Use a new comparison subdirectory')
    if out.exists():raise FileExistsError('Preserve existing comparisons')
    result={};trajectories=[];flat=[];histories={};inputs={}
    for condition,paths in DEFAULTS.items():
        cases={}
        for label,relative in zip(['baseline_5e-4','lower_1e-4'],paths):
            path=ROOT/relative;record=augment(path,read_run(path));rows=history(path);histories[(condition,label)]=rows
            if any(float(r['learning_rate'])!=(.0005 if label=='baseline_5e-4' else .0001) for r in rows):raise ValueError('Unexpected logged LR')
            for f in path.rglob('*'):
                if f.is_file() and f.suffix not in ['.pt','.xz']:inputs[str(f.relative_to(ROOT))]=hashlib.sha256(f.read_bytes()).hexdigest()
            record['training_summary']=summarize_training(rows)
            record['numerical_failure_count']=len(record.get('failures',[]))
            record['recorded_nonfinite_multinomial_results']=sum(json.loads(f.read_text()).get('nonfinite_results',0) for f in path.glob('numerics-through-*.json'))
            cases[label]=record
            for row in record['checkpoints']:inputs.update(row.get('verified_artifact_hashes',{}))
            for r in rows:trajectories.append(dict(condition=condition,run=label,**r))
            for r in record['checkpoints']:flat.append(dict(condition=condition,run=label,**{k:v for k,v in r.items() if k not in ['saved_per_graph','root_statistics','verified_artifact_hashes']}))
        old,new=[ROOT/path/'initialization.json' for path in paths]
        if old.exists() and new.exists():
            aa,bb=[json.loads(f.read_text()) for f in [old,new]]
            if aa['materialized_before_updates']['initialized_parameter_sha256']!=bb['materialized_before_updates']['initialized_parameter_sha256']:raise ValueError('Materialized initial weights differ; cannot label LR-only')
            cases['matched_initial_weights']=True
            low_identity=json.loads((ROOT/paths[1]/'identity.json').read_text());base_identity=json.loads((ROOT/paths[0]/'identity.json').read_text())
            pinned=low_identity['protocol']['lr_comparison']
            if hashlib.sha256(json.dumps(base_identity,sort_keys=True).encode()).hexdigest()!=pinned['baseline_identity_sha256']:raise ValueError('Baseline identity changed')
            checkpoint=ROOT/paths[0]/'checkpoints/step_00015000.pt';checkpoint_hash=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            if checkpoint_hash!=pinned['baseline_final_checkpoint_sha256']:raise ValueError('Baseline checkpoint changed')
            inputs[str(checkpoint.relative_to(ROOT))]=checkpoint_hash
        h1,h2=[histories[(condition,label)] for label in ['baseline_5e-4','lower_1e-4']]
        if h1 and h2 and [r['source_indices'] for r in h1[:len(h2)]]!=[r['source_indices'] for r in h2]:raise ValueError('Source ordering differs')
        cases['paired_checkpoints']=compare_pair(cases['baseline_5e-4'],cases['lower_1e-4'])
        result[condition]=cases
    out.mkdir(parents=True)
    (out/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    for name,rows in [('training-trajectories',trajectories),('checkpoint-comparison',flat)]:
        if rows:
            with (out/(name+'.csv')).open('w',newline='') as f:
                w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
    os.environ['MPLCONFIGDIR']=str(out/'mpl-cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(14,7))
    for i,condition in enumerate(DEFAULTS):
        for label in ['baseline_5e-4','lower_1e-4']:
            rows=histories[(condition,label)]
            if not rows:continue
            x=[int(r['optimizer_step']) for r in rows];loss=[float(r['train_loss']) for r in rows]
            if len(rows)>=250:axes[i,0].plot(x[249:],np.convolve(loss,np.ones(250)/250,'valid'),label=label)
            v=[r for r in rows if r['validation_loss']]
            axes[i,1].plot([int(r['optimizer_step']) for r in v],[float(r['validation_loss']) for r in v],label=label)
            axes[i,2].plot(x,[float(r['gradient_norm_pre_clip']) for r in rows],label=label,lw=.5,alpha=.7)
        for ax,title in zip(axes[i],['Trailing 250-update training loss','Calibrated validation','Gradient L2 norm']):
            ax.set(title=condition+': '+title,xlabel='Optimizer updates');ax.grid(alpha=.2)
            if ax.lines:ax.legend(fontsize=7)
        axes[i,2].set_yscale('log')
    fig.tight_layout();fig.savefig(out/'learning-comparison.png',dpi=170);fig.savefig(out/'learning-comparison.pdf');plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for i,condition in enumerate(DEFAULTS):
        for label in ['baseline_5e-4','lower_1e-4']:
            rows=[r for r in result[condition][label]['checkpoints'] if r['evaluation_exists']]
            for ax,key in zip(axes[i],['psd_mmd2_degree','psd_mmd2_clustering','nodes_w1']):
                values=[r for r in rows if r.get(key) is not None]
                if values:ax.plot([r['step'] for r in values],[r[key] for r in values],marker='o',label=label)
                ax.set(title=condition+': '+key,xlabel='Optimizer updates');ax.grid(alpha=.2)
        for ax in axes[i]:
            if ax.lines:ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/'structural-comparison.png',dpi=170);fig.savefig(out/'structural-comparison.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,condition in zip(axes,DEFAULTS):
        for label in ['baseline_5e-4','lower_1e-4']:
            rows=histories[(condition,label)]
            if rows:
                values=np.sort([float(r['gradient_norm_pre_clip']) for r in rows]);ax.plot(values,np.arange(1,len(values)+1)/len(values),label=label)
        ax.set(title=condition+' gradient distribution',xlabel='Gradient L2 norm',ylabel='Empirical cumulative fraction',xscale='symlog')
        ax.grid(alpha=.2)
        if ax.lines:ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(out/'gradient-distributions.png',dpi=170);fig.savefig(out/'gradient-distributions.pdf');plt.close(fig)
    lines=['# Saved-record constant-LR comparison','','Missing runs/evaluations remain missing. Lower-minus-baseline deltas are descriptive; one matched training seed per dataset does not establish significance.','', '| Dataset | Run | Status | Updates | Gradient P99 |','|---|---|---|---:|---:|']
    for condition,cases in result.items():
        for label in ['baseline_5e-4','lower_1e-4']:
            r=cases[label];g=r['training_summary']['gradients'] or {};lines.append('| '+' | '.join(map(str,[condition,label,r['status'],r['training_summary']['updates'],g.get('p99')]))+' |')
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in inputs.items())
    (out/'input-record-hashes.json').write_text(json.dumps(inputs,indent=2)+'\n')
    print('\n'.join(lines))

if __name__=='__main__':main()
