"""Saved BN-buffer inspection, paired-mode plots and summary tables only."""
from pathlib import Path
import json,csv,hashlib,os
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
os.environ['MPLCONFIGDIR']=str(HERE/'mpl-cache')
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    out=HERE/'bn-buffer-diagnostics.json'
    if out.exists():raise FileExistsError(out)
    torch.set_num_threads(1);result=json.loads((HERE/'results.json').read_text());bn=[]
    for row in result['generation']:
        directory=(ROOT/row['metrics_path']).parents[1]
        state=torch.load(directory/'inference-bn-buffers.pt',map_location='cpu',weights_only=False)
        values=torch.cat([v['running_var'].flatten().double() for v in state.values()]);means=torch.cat([v['running_mean'].flatten().double() for v in state.values()])
        bn.append(dict(condition=row['condition'],step=row['step'],modules=len(state),finite_variances=bool(torch.isfinite(values).all()),finite_means=bool(torch.isfinite(means).all()),
            minimum_variance=float(values.min()),median_variance=float(values.median()),maximum_variance=float(values.max()),negative_variances=int((values<0).sum()),
            zero_variance_channels=int((values==0).sum()),total_channels=values.numel(),
            caveat='No BN input activations were evaluated; small variance alone does not establish a failure mechanism'))
    out.write_text(json.dumps(bn,indent=2)+'\n')
    with (HERE/'validation-history.csv').open() as f:rows=list(csv.DictReader(f))
    fig,axes=plt.subplots(1,2,figsize=(11,3.8));differences={}
    for ax,condition in zip(axes,['WS p=0','IMDB A']):
        v=[r for r in rows if r['condition']==condition];a=[float(r['calibrated_loss']) for r in v];b=[float(r['ordinary_loss']) for r in v]
        ax.plot([int(r['step']) for r in v],a,label='Calibrated (primary)',marker='o',ms=2)
        ax.plot([int(r['step']) for r in v],b,label='Stored BN diagnostic',ls='--')
        ax.set(title=condition+' saved validation modes',xlabel='Optimizer updates',ylabel='Validation objective',yscale='log');ax.legend(fontsize=7);ax.grid(alpha=.2)
        differences[condition]=dict(mean_absolute_difference=float(np.mean(np.abs(np.array(a)-b))),max_absolute_difference=float(np.max(np.abs(np.array(a)-b))))
    fig.tight_layout();fig.savefig(HERE/'bn-validation-modes.png',dpi=170);fig.savefig(HERE/'bn-validation-modes.pdf');plt.close(fig)
    (HERE/'bn-mode-differences.json').write_text(json.dumps(differences,indent=2)+'\n')
    costs=[]
    for condition,row in result['cost'].items():
        costs.append(dict(condition=condition,logged_compute_projection_minutes=row['logged_30000_projection_seconds']/60,
                         artifact_elapsed_projection_minutes=row['artifact_elapsed_linear_30000_seconds']/60))
    with (HERE/'cost-projections.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(costs[0]));w.writeheader();w.writerows(costs)
    guard=json.loads((HERE/'inputs-sha256.json').read_text());assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in guard.items())
    (HERE/'supplement-verification.json').write_text(json.dumps(dict(inputs_unchanged=True,model_forwards=0,derived_bn_buffer_artifacts_inspected=6,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')

if __name__=='__main__':main()
