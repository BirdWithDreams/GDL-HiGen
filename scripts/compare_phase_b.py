"""Read Phase B records, including inherited WS baseline. Never run models."""
import argparse,csv,hashlib,json,math,statistics
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];STEPS=[5000,10000,15000]


def read_run(path):
    path=Path(path);path=path if path.is_absolute() else ROOT/path
    if not (path/'history.csv').exists():return dict(run=str(path),status='not_started',checkpoints=[])
    with (path/'history.csv').open() as f:history=list(csv.DictReader(f))
    completion=json.loads((path/'completion.json').read_text()) if (path/'completion.json').exists() else {}
    result=dict(run=str(path),status=completion.get('reason','in_progress_or_interrupted'),updates=int(history[-1]['optimizer_step']) if history else 0,
        new_stage_updates=max(0,len(history)-(5000 if (path/'lineage.json').exists() else 0)),
        max_gradient=max((float(r['gradient_norm_pre_clip']) for r in history),default=None),
        failures=(path/'failures.jsonl').read_text().splitlines() if (path/'failures.jsonl').exists() else [],checkpoints=[])
    for step in STEPS:
        row=dict(step=step,checkpoint_exists=(path/f'checkpoints/step_{step:08d}.pt').exists(),evaluation_exists=False)
        h=next((r for r in history if int(r['optimizer_step'])==step),{})
        for k in ['train_loss','validation_loss','learning_rate','gradient_norm_pre_clip']:row[k]=float(h[k]) if h.get(k) not in ['',None] else None
        directory=path/f'generation-step-{step:08d}';metrics=directory/'validation-evaluation/metrics.json';communities=directory/'community-diagnostics.json'
        pointer=path/f'inherited-evaluations/step_{step:08d}.json'
        if not metrics.exists() and pointer.exists():
            inherited=json.loads(pointer.read_text());metrics=Path(inherited['source_metrics'])
            if hashlib.sha256(metrics.read_bytes()).hexdigest()!=inherited['source_metrics_sha256']:raise ValueError('Inherited evaluation changed')
            row['inherited_evaluation']=True;communities=pointer.parent/f'communities_{step:08d}.json'
        if metrics.exists():
            evaluation=json.loads(metrics.read_text())
            if (evaluation['stage'],evaluation['reference_split'])!=('development','validation'):raise ValueError('Test evaluation not allowed in Phase B comparison')
            row['evaluation_exists']=True;row['metrics_path']=str(metrics);m=evaluation['metrics'];row['reference_source_ids']=evaluation['reference_source_ids']
            for k in ['generated_count','basic_valid_count','hierarchy_valid_count','connectivity_fraction','psd_mmd2_degree','psd_mmd2_clustering','metrics_unavailable']:row[k]=m.get(k)
            for k in ['nodes','density','mean_degree','mean_clustering','triangles']:
                row[k+'_generated_mean']=m.get(k,{}).get('generated_mean');row[k+'_w1']=m.get(k,{}).get('wasserstein_1')
            row['node_count_frequencies']=dict(Counter(str(n) for n in m.get('nodes',{}).get('generated',[])))
            row['exact_topology_classes']=m.get('diversity',{}).get('exact_topology_classes')
            weights=m.get('weight_diagnostics',[])
            for k in ['binary_edges','weighted_mass']:
                row[k+'_mean']=statistics.mean(w[k] for w in weights) if weights else None
            row['maximum_edge_weight']=max((w['maximum_weight'] for w in weights),default=None)
        if communities.exists():row['community_distributions']=json.loads(communities.read_text())['summary']
        if (directory/'failure.json').exists():row['generation_failure']=json.loads((directory/'failure.json').read_text())
        result['checkpoints'].append(row)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runs',nargs=2,default=['exp/protocol-engineering/phase-b-ws0-a','exp/protocol-engineering/phase-b-imdb-a']);p.add_argument('--output',required=True)
    a=p.parse_args();out=Path(a.output);out=out.resolve() if out.is_absolute() else (ROOT/out).resolve()
    if not out.is_relative_to(ROOT/'reports/development-phase-b') or out==ROOT/'reports/development-phase-b':raise ValueError('Use new comparison subdirectory')
    if out.exists():raise FileExistsError('Never overwrite a comparison')
    result={name:read_run(path) for name,path in zip(['WS p=0','IMDB A'],a.runs)};out.mkdir(parents=True)
    (out/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    rows=[dict(condition=name,**r) for name,run in result.items() for r in run['checkpoints']]
    if rows:
        fields=list(dict.fromkeys(k for r in rows for k in r))
        with (out/'checkpoints.csv').open('w',newline='') as f:w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
    lines=['# Phase B saved-record comparison','','| Condition | Status | Total updates | New stage updates | Max gradient |','|---|---|---:|---:|---:|']
    for name,run in result.items():lines.append('| '+' | '.join(map(str,[name,run['status'],run.get('updates',0),run.get('new_stage_updates',0),run.get('max_gradient')]))+' |')
    lines+=['','Metrics are validation-only, per-dataset development diagnostics. Missing artifacts remain missing. Different graph families, sizes and densities prevent causal cross-dataset interpretations. One training seed per dataset is exploratory.']
    (out/'COMPARISON.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))

if __name__=='__main__':main()
