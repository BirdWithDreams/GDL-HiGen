"""Saved-record-only main summary: no model imports, generation, or evaluation."""
import argparse
import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
STEPS=[5000,10000,15000]


def summary(values,expected=3):
    good=[v for v in values if isinstance(v,(int,float)) and math.isfinite(v)]
    return dict(n=len(good),expected=expected,mean=statistics.mean(good) if len(good)==expected else None,sample_sd=statistics.stdev(good) if len(good)==expected and expected>1 else None)


def flatten(m):
    row={k:m.get(k) for k in ['generated_count','basic_valid_count','hierarchy_valid_count','connectivity_fraction','psd_mmd2_degree','psd_mmd2_clustering','metrics_unavailable']}
    for k in ['nodes','density','mean_degree','mean_clustering','triangles']:
        for field in ['generated_mean','reference_mean','wasserstein_1','absolute_mean_difference']:row[k+'_'+field]=m.get(k,{}).get(field)
    weights=m.get('weight_diagnostics',[])
    for k in ['binary_edges','weighted_mass']:row[k+'_mean']=statistics.mean(w[k] for w in weights) if weights else None
    row['maximum_weight']=max((w['maximum_weight'] for w in weights),default=None)
    row['exact_topology_classes']=m.get('diversity',{}).get('exact_topology_classes')
    row['node_frequencies']=dict(Counter(m.get('nodes',{}).get('generated',[])))
    return row


def collect():
    jobs=json.loads((ROOT/'configs/main_v1/matrix.json').read_text())['jobs'];rows=[];status=[]
    for job in jobs:
        run=ROOT/job['run_dir'];completion=json.loads((run/'completion.json').read_text()) if (run/'completion.json').exists() else {}
        status.append(dict(job=job['job'],completion=completion,failures=(run/'failures.jsonl').read_text().splitlines() if (run/'failures.jsonl').exists() else []))
        for split in ['validation','test']:
            for step in (STEPS if split=='validation' else [15000]):
                directory=run/f'generation-step-{step:08d}';path=directory/('validation-evaluation' if split=='validation' else 'test-final-evaluation')/'metrics.json'
                row=dict(job=job['job'],condition=job['condition'],seed=job['training_seed'],sampling_seed=job['sampling_seed'],step=step,split=split,status='missing',metrics_path=str(path))
                if path.exists():
                    record=json.loads(path.read_text())
                    if record['reference_split']!=split or record['stage']!=('development' if split=='validation' else 'final'):raise ValueError('Split/stage mismatch')
                    row.update(flatten(record['metrics']));row['status']='available' if not record['metrics'].get('metrics_unavailable') else 'unmeasurable_retained'
                    row['reference_source_ids']=record['reference_source_ids']
                for filename,key in [('failure.json','generation_failure'),('community-diagnostics.json','communities'),('completion-diagnostics.json','completion_diagnostics')]:
                    if (directory/filename).exists():row[key]=json.loads((directory/filename).read_text())
                communities=row.get('communities',{}).get('communities',[])
                if communities and all(r.get('error') is None for r in communities):
                    row['mean_community_size']=statistics.mean(r['nodes'] for r in communities)
                    row['max_community_size']=max(r['nodes'] for r in communities)
                    row['mean_communities_per_graph']=len(communities)/row['communities']['samples']
                    row['internal_budget_deficit_total']=sum(r['parent_internal_budget']-r['weighted_internal_mass'] for r in communities)
                sampling=directory/'sampling.json'
                if sampling.exists() and path.exists():
                    roots=json.loads(sampling.read_text())['root_statistics'];weights=record['metrics'].get('weight_diagnostics',[])
                    if len(roots)==len(weights):
                        deficits=[r[2]-w['weighted_mass'] for r,w in zip(roots,weights)]
                        row['root_budget_deficit_mean']=statistics.mean(deficits)
                        row['root_budget_mismatch_count']=sum(abs(d)>1e-8 for d in deficits)
                rows.append(row)
    # RQ2 paired differences only; never pair different RQ1 training-seed numbers.
    paired=[]
    metric_keys=sorted({k for r in rows for k,v in r.items() if isinstance(v,(int,float)) and k not in ['seed','step','sampling_seed']})
    for b in [r for r in rows if r['condition']=='imdb-b']:
        a=next(r for r in rows if r['condition']=='imdb-a' and (r['seed'],r['step'],r['split'])==(b['seed'],b['step'],b['split']))
        if a.get('reference_source_ids')!=b.get('reference_source_ids'):raise ValueError('A/B evaluation references differ')
        paired.append(dict(seed=b['seed'],step=b['step'],split=b['split'],**{k:(b[k]-a[k] if isinstance(a.get(k),(int,float)) and isinstance(b.get(k),(int,float)) else None) for k in metric_keys}))
    aggregate=[]
    for condition in dict.fromkeys(j['condition'] for j in jobs):
        for split in ['validation','test']:
            for step in (STEPS if split=='validation' else [15000]):
                group=[r for r in rows if (r['condition'],r['split'],r['step'])==(condition,split,step)]
                for metric in metric_keys:aggregate.append(dict(condition=condition,split=split,step=step,metric=metric,**summary([r.get(metric) for r in group])))
    paired_summary=[]
    for split in ['validation','test']:
        for step in (STEPS if split=='validation' else [15000]):
            group=[r for r in paired if (r['split'],r['step'])==(split,step)]
            for metric in metric_keys:paired_summary.append(dict(split=split,step=step,metric=metric,**summary([r.get(metric) for r in group])))
    baselines=[dict(path=str(p),**json.loads(p.read_text())) for p in sorted((ROOT/'exp/main-research-v1/calibration').glob('**/*.json')) if p.name!='provenance.json']
    calibration_rows=[]
    for r in baselines:
        p=Path(r['path']);method=('real_real' if p.name.startswith('real-real') else ('er_train_joint' if 'er_train_joint' in p.name else 'degree_switch_train'))
        calibration_rows.append(dict(cohort=p.parent.name if method=='real_real' else p.parent.parent.name,method=method,split=r['reference_split'],seed=r.get('seed',r.get('provenance',{}).get('seed')),path=r['path'],**flatten(r['metrics'])))
    calibration_aggregate=[]
    for cohort,method,split in sorted({(r['cohort'],r['method'],r['split']) for r in calibration_rows}):
        group=[r for r in calibration_rows if (r['cohort'],r['method'],r['split'])==(cohort,method,split)]
        for metric in metric_keys:calibration_aggregate.append(dict(cohort=cohort,method=method,split=split,metric=metric,**summary([r.get(metric) for r in group])))
    return dict(rows=rows,status=status,aggregate=aggregate,paired_B_minus_A=paired,paired_summary=paired_summary,calibration=baselines,calibration_rows=calibration_rows,calibration_aggregate=calibration_aggregate)


def csv_file(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fields);w.writeheader();w.writerows({k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in rows)


def write(result,out):
    if out.exists():raise FileExistsError('Use a new saved-record comparison directory')
    if not out.resolve().is_relative_to(ROOT/'reports/main-experiments-v1'):raise ValueError('Use isolated main report subdirectory')
    out.mkdir(parents=True)
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    for key in ['rows','aggregate','paired_B_minus_A','paired_summary','calibration_rows','calibration_aggregate']:csv_file(out/(key+'.csv'),result[key])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for split in ['validation','test']:
        fig,axes=plt.subplots(1,3,figsize=(13,4))
        for ax,metric in zip(axes,['psd_mmd2_degree','psd_mmd2_clustering','nodes_wasserstein_1']):
            for condition in dict.fromkeys(r['condition'] for r in result['rows']):
                records=[r for r in result['aggregate'] if r['condition']==condition and r['split']==split and r['metric']==metric and r['mean'] is not None]
                if records:ax.errorbar([r['step'] for r in records],[r['mean'] for r in records],yerr=[r['sample_sd'] for r in records],marker='o',label=condition)
                for r in result['rows']:
                    if r['condition']==condition and r['split']==split and isinstance(r.get(metric),(int,float)):ax.scatter(r['step'],r[metric],s=12,alpha=.4)
            ax.set(title=metric,xlabel='Optimizer updates');ax.grid(alpha=.2)
        handles,labels=axes[0].get_legend_handles_labels()
        if handles:fig.legend(handles,labels,loc='lower center',ncol=6)
        fig.tight_layout(rect=[0,.08,1,1]);fig.savefig(out/f'{split}-quality.png',dpi=160);plt.close(fig)
    lines=['# Frozen main saved-record summary','','Primary result: terminal step 15,000; secondary trajectories are diagnostics. Mean and sample SD require all three finite seed values. Missing/invalid results are retained explicitly, never silently excluded. A/B differences are B minus A for each matched training seed. Three seeds do not establish significance or generality. Historical test exposure limits confirmatory claims.','','| Condition | Split | Step | Metric | Mean | Sample SD | n |','|---|---|---:|---|---:|---:|---:|']
    for r in result['aggregate']:
        if r['step']==15000 and r['metric'] in ['psd_mmd2_degree','psd_mmd2_clustering','nodes_wasserstein_1']:lines.append('| '+' | '.join(str(r[k]) for k in ['condition','split','step','metric','mean','sample_sd','n'])+' |')
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);a=p.parse_args();out=Path(a.output);out=out if out.is_absolute() else ROOT/out;write(collect(),out)
