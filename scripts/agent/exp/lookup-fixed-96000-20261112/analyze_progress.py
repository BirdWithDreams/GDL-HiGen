import json,csv
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
x=json.loads((root/'results-20261113.json').read_text())
b=json.loads((root.parent/'lookup-pair-4800-20261112/results-20261112.json').read_text())['runs']['corrected']['metrics']
ms=[b]+x['evaluations'];f=ms[-1]
assert x['state']=='finished' and x['complete']['step']==96000 and len(x['evaluations'])==29
mapping={'loss/train_eval':'train/eval_nll','loss/validation':'validation/nll','loss/validation_coarse':'validation/level_0/community_nll',**{f'mmd/{a}_x1000':f'validation/mmd_{b}_x1000' for a,b in [('degree','degree'),('clustering','clustering'),('orbits','4orbits'),('spectral','spectral')]}}
for m in ms:
 row=next(r for r in x['history'] if r['step']==m['optimizer_step'] and 'mmd/degree_x1000' in r)
 for online,local in mapping.items():assert abs(row[online]-m['scalars'][local])<1e-10
for m in x['evaluations']:
 prefix=f"evaluations/step_{m['optimizer_step']:09d}/"
 for name in ('metrics.json','generated_graphs.pickle.xz'):
  assert any(v['name']==prefix+name and v['size']>0 for v in x['files'])
labels=['Train NLL','Validation NLL','Degree MMD','Clustering MMD','Orbit MMD','Spectral MMD']
keys=['train/eval_nll','validation/nll']+[f'validation/mmd_{k}_x1000' for k in ('degree','clustering','4orbits','spectral')]
lines=['# Corrected run: completed 96,000-step results','','Job74844 completed successfully in8h24m04s, exit0:0. Same W&B run b87fa696. All29 new evaluations match online history to serialization precision, and all58 detailed metric/generated-graph files are present and nonempty. No experiments launched or modified during this analysis.','','## Endpoint versus4,800','','MMD values below are x1,000, mean over three sampling seeds with32 graphs each; lower is better.','','| Metric |4,800|96,000|Change|','|---|---:|---:|---:|']
for label,key in zip(labels,keys):
 u,v=b['scalars'][key],f['scalars'][key];lines.append(f'|{label}|{u:.6f}|{v:.6f}|{100*(v/u-1):+.2f}%|')
lines+=['','## Full trajectory','','|Step|Train NLL|Validation NLL|Degree|Clustering|Orbit|Spectral|','|---:|---:|---:|---:|---:|---:|---:|']
for m in ms:lines.append('|'+str(m['optimizer_step'])+'|'+'|'.join(f"{m['scalars'][k]:.5f}" for k in keys)+'|')
old={v['file']:v for v in b['losses_by_graph']['validation']}
d=np.array([v['nll']-old[v['file']]['nll'] for v in f['losses_by_graph']['validation']])
lines+=['','## Generalization and components','',f'Validation NLL worsened on {int((d>0).sum())}/32 graphs. Mean paired increase {d.mean():.6f}; median increase {np.median(d):.6f}. This is not a single extreme-graph artifact.']
for key in ['validation/level_0/community_nll','validation/leaf_community_nll','validation/leaf_bipart_nll']:
 lines.append(f"- {key}: {b['scalars'][key]:.6f} to {f['scalars'][key]:.6f}.")
lines+=['','The large training-loss decrease with rising held-out loss is strong evidence of overfitting in the normalized repository objective. Deterioration is concentrated in leaf-community loss. The bipartite component is nearly constant; that observation alone does not establish an additional implementation bug. No post4,800 evaluated checkpoint improves validation NLL.','','## Generation consistency','','|Sampling seed|Degree4,800 /96,000|Clustering|Orbit|Spectral|','|---:|---:|---:|---:|---:|']
for u,v in zip(b['replicates'],f['replicates']):
 assert u['seed']==v['seed']
 pairs=[f"{1000*u['scores']['validation'][k]:.4f} / {1000*v['scores']['validation'][k]:.4f}" for k in ['mmd_degree','mmd_clustering','mmd_4orbits','mmd_spectral']]
 lines.append('|'+str(u['seed'])+'|'+'|'.join(pairs)+'|')
lines+=['','## Descriptive best observed checkpoints','','These are retrospective per-metric minima across29 continuation evaluations plus the4,800 baseline, not a single selected model or unbiased performance estimate.','','|Metric|Step|Value|','|---|---:|---:|']
for label,key in zip(labels[1:],keys[1:]):
 m=min(ms,key=lambda m:m['scalars'][key]);lines.append(f"|{label}|{m['optimizer_step']}|{m['scalars'][key]:.6f}|")
lines+=['','Some generation statistics improve beyond4,800, but the gains fluctuate and do not coincide with improving validation likelihood. Final degree/orbit scores are better, clustering changes modestly, and spectral worsens. The fixed96,000 endpoint is not uniformly better than intermediate checkpoints. This supports continued partial generation improvement despite severe objective overfitting, not overall recovery of the paper results. The original-lookup control stopped at4,800, so this extension cannot estimate the correction effect at96,000.','', '[W&B run](https://wandb.ai/zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility/runs/b87fa696)']
(root/'RESULTS-20261113.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
with (root/'trajectory-20261113.csv').open('w',newline='') as h:
 w=csv.writer(h);w.writerow(['step']+labels)
 for m in ms:w.writerow([m['optimizer_step']]+[m['scalars'][k] for k in keys])
print('\n'.join(lines[:17]));print('Validation graphs worse',int((d>0).sum()))
print('\n'.join(lines[lines.index('## Generation consistency'):lines.index('## Descriptive best observed checkpoints')]))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
for ax,label,key in zip(axes.flat,labels,keys):
 ax.plot([m['optimizer_step']/1000 for m in ms],[m['scalars'][key] for m in ms],marker='.',color='#2474ab')
 ax.axhline(b['scalars'][key],color='#ba5344',ls='--',lw=1,label='4,800-step baseline')
 ax.set_title(label+(' ×1,000' if 'MMD' in label else ''));ax.set_xlabel('Optimizer steps (thousands)');ax.grid(alpha=.2)
axes.flat[0].legend(fontsize=8)
fig.suptitle('Corrected lookup: longer training improves some graph statistics but overfits validation loss')
fig.savefig(root/'trajectory-20261113.png',dpi=160)
print('Verified29 evaluations,58 attachments; report and plot saved.')
