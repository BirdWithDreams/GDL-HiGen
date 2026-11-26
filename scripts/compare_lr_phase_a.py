"""Read saved Phase A records only. No Torch/model/generation/evaluation calls."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[1]
STEPS=[1000,2500,5000]


def read_run(folder):
    folder=Path(folder);folder=folder if folder.is_absolute() else ROOT/folder
    if not (folder/'history.csv').exists():return dict(run=str(folder),status='not_started',history=[],structural=[])
    with (folder/'history.csv').open() as f:history=list(csv.DictReader(f))
    last=history[-1] if history else {};loss=[float(r['train_loss']) for r in history]
    norms=[float(r['gradient_norm_pre_clip']) for r in history]
    completion=json.loads((folder/'completion.json').read_text()) if (folder/'completion.json').exists() else {}
    valid=[r for r in history if r.get('validation_loss') not in ['',None]]
    records=[]
    for step in STEPS:
        generation=folder/f'generation-step-{step:08d}';path=generation/'validation-evaluation/metrics.json'
        record=dict(step=step,checkpoint_exists=(folder/f'checkpoints/step_{step:08d}.pt').exists(),evaluation_exists=path.exists())
        h=next((r for r in history if int(r['optimizer_step'])==step),{})
        for key in ['train_loss','validation_loss','learning_rate','gradient_norm_pre_clip']:
            record[key]=float(h[key]) if h.get(key) not in ['',None] else None
        if path.exists():
            evaluation=json.loads(path.read_text())
            if (evaluation['stage'],evaluation['reference_split'])!=('development','validation'):raise ValueError('Non-development evaluation in Phase A')
            metrics=evaluation['metrics'];record['reference_source_ids']=evaluation['reference_source_ids']
            for key in ['psd_mmd2_degree','psd_mmd2_clustering','connectivity_fraction','basic_valid_count','hierarchy_valid_count','generated_count','metrics_unavailable']:
                record[key]=metrics.get(key)
            for key in ['nodes','density','mean_degree','mean_clustering','triangles']:
                record[key+'_generated_mean']=metrics.get(key,{}).get('generated_mean')
                record[key+'_wasserstein_1']=metrics.get(key,{}).get('wasserstein_1')
            record['topology_classes']=metrics.get('diversity',{}).get('exact_topology_classes')
        if (generation/'failure.json').exists():record['generation_failure']=json.loads((generation/'failure.json').read_text())
        records.append(record)
    return dict(run=str(folder),status=completion.get('reason','in_progress_or_interrupted'),
        optimizer_steps=int(last.get('optimizer_step',0)),durable_checkpoint_present=(folder/'checkpoints/latest.pt').exists(),
        initial_training_loss=loss[0] if loss else None,final_training_loss=loss[-1] if loss else None,
        last_100_training_loss_mean=statistics.mean(loss[-100:]) if loss else None,
        final_validation_loss=float(valid[-1]['validation_loss']) if valid else None,
        final_learning_rate=float(last['learning_rate']) if last else None,
        max_gradient_norm=max(norms) if norms else None,
        nonfinite_logged_values=sum(not math.isfinite(v) for v in loss+norms),
        failure_records=(folder/'failures.jsonl').read_text().splitlines() if (folder/'failures.jsonl').exists() else [],
        history=history,structural=records)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',nargs=2,default=['exp/protocol-engineering/lr-phase-a-ws0-a','exp/protocol-engineering/lr-phase-a-ws0-b'])
    p.add_argument('--output',required=True);a=p.parse_args();out=Path(a.output)
    out=out.resolve() if out.is_absolute() else (ROOT/out).resolve()
    if not out.is_relative_to(ROOT/'reports/lr-pilot-phase-a') or out==ROOT/'reports/lr-pilot-phase-a':raise ValueError('Comparison output must be a new child of reports/lr-pilot-phase-a')
    if out.exists():raise FileExistsError('Never overwrite saved comparison')
    result={candidate:read_run(folder) for candidate,folder in zip(['A','B'],a.runs)}
    pairs=[]
    for aa,bb in zip(result['A']['structural'],result['B']['structural']):
        if aa.get('evaluation_exists') and bb.get('evaluation_exists'):
            if aa['reference_source_ids']!=bb['reference_source_ids']:raise ValueError('Mismatched validation references')
            delta={key:bb[key]-aa[key] for key in ['psd_mmd2_degree','psd_mmd2_clustering','nodes_generated_mean','density_generated_mean','mean_clustering_generated_mean'] if aa.get(key) is not None and bb.get(key) is not None}
            pairs.append(dict(step=aa['step'],B_minus_A=delta))
    out.mkdir(parents=True)
    (out/'comparison.json').write_text(json.dumps(dict(runs=result,paired_checkpoints=pairs,interpretation='One training seed; development-only exploratory LR comparison, not a final test or convergence claim'),indent=2)+'\n')
    rows=[dict(candidate=c,**r) for c,run in result.items() for r in run['structural']]
    if rows:
        fields=list(dict.fromkeys(k for r in rows for k in r))
        with (out/'checkpoints.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
    lines=['# Phase A saved-record comparison','', '| Candidate | Status | Updates | Last training loss | Last validation loss | Maximum gradient norm |', '|---|---|---:|---:|---:|---:|']
    for c,r in result.items():lines.append('| '+' | '.join(map(str,[c,r['status'],r.get('optimizer_steps',0),r.get('final_training_loss'),r.get('final_validation_loss'),r.get('max_gradient_norm')]))+' |')
    lines+=['','See checkpoints.csv for every available predefined checkpoint. Missing evaluations remain missing; nothing is generated or evaluated by this script.','', 'Paired deltas are B minus A. Only a single training seed is planned; do not infer generality.']
    (out/'COMPARISON.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))


if __name__=='__main__':main()
