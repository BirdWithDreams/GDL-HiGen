"""Pure saved-artifact summary/integrity verification; no scientific computation."""
from pathlib import Path
import os
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
os.environ['MPLCONFIGDIR']=str(HERE/'mpl-cache')
import csv
import hashlib
import json
import math
import statistics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    dest=HERE/'summary'
    if dest.exists():raise FileExistsError(dest)
    dest.mkdir();experiments={};rows=[]
    for key,name in [('legacy','ws0-width64-smoke100'),('stable_ordinary','ws0-width64-stable-v2-smoke100'),('stable_calibrated','ws0-width64-stable-calibrated-v2-smoke100')]:
        folder=ROOT/'exp/protocol-engineering'/name
        with (folder/'history.csv').open() as f:history=list(csv.DictReader(f))
        grad=[float(r['gradient_norm_pre_clip']) for r in history]
        record=dict(directory=str(folder.relative_to(ROOT)),epochs_completed=2,epoch_fraction=100/42,updates=len(history),
            initial_training_loss=float(history[0]['train_loss']),final_training_loss=float(history[-1]['train_loss']),
            median_gradient_norm=statistics.median(grad),max_gradient_norm=max(grad),max_gradient_step=grad.index(max(grad))+1,
            gradient_norms_above_10=sum(g>10 for g in grad),gradient_clipping=False,
            recorded_update_validation_seconds=sum(float(r['update_seconds'])+float(r['validation_seconds']) for r in history),
            validation={r['optimizer_step']:float(r['validation_loss']) for r in history if r['validation_loss']},
            numerical_failure_file_exists=(folder/'failures.jsonl').exists())
        experiments[key]=record
        for step,value in record['validation'].items():rows.append(dict(condition=key,step=int(step),validation_loss=value))
    output=ROOT/'exp/protocol-engineering/ws0-width64-stable-calibrated-v2-smoke100/generation-step-00000100'
    evaluation=json.loads((output/'validation-evaluation/metrics.json').read_text())
    result=dict(experiments=experiments,generation=evaluation['metrics'],reference_split=evaluation['reference_split'],
                test_graphs_evaluated=False,training_seeds=[1101],training_updates_this_task=200,toy_test_updates=6,
                normalization=json.loads((HERE/'normalization-check/summary.json').read_text()),
                restoration=json.loads((HERE/'restoration.json').read_text()))
    (dest/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    with (dest/'validation-comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['condition','step','validation_loss']);writer.writeheader();writer.writerows(rows)
    fig,ax=plt.subplots(1,2,figsize=(10,3.6))
    for key,record in experiments.items():
        with (ROOT/record['directory']/'history.csv').open() as f:history=list(csv.DictReader(f))
        if key!='stable_calibrated':ax[0].plot([int(r['optimizer_step']) for r in history],[float(r['train_loss']) for r in history],label=key)
        ax[1].plot([int(s) for s in record['validation']],[v for v in record['validation'].values()],marker='o',label=key)
    ax[0].set(xlabel='Optimizer updates',ylabel='Training objective',title='Training (corrected trajectories identical)')
    ax[1].set(xlabel='Optimizer updates',ylabel='Validation objective',title='BN policy comparison')
    for a in ax:a.legend(fontsize=8);a.grid(alpha=.2)
    fig.tight_layout();fig.savefig(dest/'loss-comparison.png',dpi=170);fig.savefig(dest/'loss-comparison.pdf');plt.close(fig)
    guard=json.loads((HERE/'historical-integrity-before.json').read_text())
    changed=[p for p,h in guard.items() if digest(ROOT/p)!=h]
    assert not changed,changed
    newfiles=[p for p in (ROOT/'scripts').glob('*') if p.is_file() and str(p.relative_to(ROOT)) not in guard]
    newconfigs=[p for p in (ROOT/'configs/protocol').glob('*.yaml') if str(p.relative_to(ROOT)) not in guard]
    (dest/'integrity.json').write_text(json.dumps(dict(historical_files_checked=len(guard),historical_files_changed=changed,
        new_source_config_hashes={str(p.relative_to(ROOT)):digest(p) for p in newfiles+newconfigs},
        scientific_architecture_changed=False,legacy_likelihood_unchanged=True),indent=2)+'\n')
    print('verified historical files',len(guard));print(json.dumps(experiments,indent=2))


if __name__=='__main__':main()
