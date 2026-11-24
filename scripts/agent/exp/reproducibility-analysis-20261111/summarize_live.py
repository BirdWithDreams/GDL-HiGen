"""Summarize read-only snapshots and plot observed metric trajectories."""
import json,csv,math,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from utils.sbm_monitor import graphs_from_files
OUT=Path(__file__).resolve().parent
d=json.loads((OUT/'live_piz_snapshot.json').read_text(encoding='utf-8-sig'))
w=json.loads((OUT/'live_wandb_snapshot.json').read_text(encoding='utf-8-sig'))
metrics=['mmd_degree','mmd_clustering','mmd_4orbits','mmd_spectral']
summary=[];history=[]
for name,run in d['runs'].items():
    rows=run['evaluation_history'];last=rows[-1]
    allrows=d['runs']['R5']['evaluation_history']+rows if name=='R9' else rows
    best=min(allrows,key=lambda x:x['validation/nll'])
    ws=next(x for x in w['runs'].values() if x['name']==name+'-SBM')
    summary.append({'run':name,'state':ws['state'],'latest_training_step':ws['latest_training']['optimizer_step'],
        'evaluated_step':last['optimizer_step'],'training_graphs':128 if name in ['R1','R2'] else 1280,
        'effective_batch':20 if name=='R10' else 2,'train_eval_nll':last['train/eval_nll'],
        'val_nll':last['validation/nll'],'audit_nll':last['validation_audit/nll'],
        'best_validation_nll':best['validation/nll'],'best_nll_step':best['optimizer_step'],
        **{k:last['validation/'+k+'_x1000'] for k in metrics}})
    for row in rows:history.append({'run':name,**row})
with (OUT/'run_summary.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
(OUT/'evaluation_history.json').write_text(json.dumps(history,indent=2)+'\n')
print('LATEST_RUN_SUMMARY',json.dumps(summary,indent=2))
uniform={}
files=sorted((ROOT/'data/paper_candidates/SBM/model_higen_dev_BFSDC_precompute').glob('*.p'))
graphs=graphs_from_files(files)
for path,g in zip(files,graphs):
    sizes={};counts={}
    for v,a in g.nodes(data=True):sizes[a['part_id_of_node']]=sizes.get(a['part_id_of_node'],0)+1
    for u,v in g.edges():
        a,b=g.nodes[u]['part_id_of_node'],g.nodes[v]['part_id_of_node']
        if a!=b:
            pair=tuple(sorted((a,b)));counts[pair]=counts.get(pair,0)+1
    uniform[path.name]=sum(m*math.log(sizes[a]*sizes[b])-math.lgamma(m+1) for (a,b),m in counts.items())/g.number_of_edges()
uniform_checks={'analytic_mean':float(np.mean(list(uniform.values()))),'comparisons':{}}
for name,run in d['runs'].items():
    last=run['evaluation_history'][-1];step=str(last['optimizer_step'])
    saved=run['saved_metrics'][step]['losses_by_graph']['validation']
    errors=[x['leaf_bipart_nll']-uniform[Path(x['file']).name] for x in saved]
    uniform_checks['comparisons'][name]={'mean':float(np.mean([x['leaf_bipart_nll'] for x in saved])),
         'max_abs_difference':float(np.max(np.abs(errors))),'mean_difference':float(np.mean(errors)),
         'count_difference_over_1e-5':int(np.sum(np.abs(errors)>1e-5))}
(OUT/'uniform_bipart_diagnostic.json').write_text(json.dumps(uniform_checks,indent=2)+'\n')
print('UNIFORM_BIPART_DIAGNOSTIC',json.dumps(uniform_checks,indent=2))
colors={'R1':'#0f766e','R2':'#d97706','R5':'#2563eb','R9':'#7c3aed','R10':'#dc2626'}
fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
for name,run in d['runs'].items():
    rows=[r for r in run['evaluation_history'] if r['optimizer_step']>0]
    xx=[r['optimizer_step']/1000 for r in rows]
    axes[0,0].plot(xx,[r['validation/nll'] for r in rows],color=colors[name],label=name,lw=2)
    axes[0,0].plot(xx,[r['train/eval_nll'] for r in rows],color=colors[name],lw=1,ls='--')
    axes[0,1].plot(xx,[r['validation_audit/nll'] for r in rows],color=colors[name],label=name,lw=2)
    for ax,metric in zip([axes[0,2],*axes[1,:]],metrics):
        ax.plot(xx,[r['validation/'+metric+'_x1000'] for r in rows],color=colors[name],lw=1.6,marker='.',ms=3)
titles=['Original validation (solid) / train (dashed)','Independent audit: 512 graphs','Degree discrepancy','Clustering discrepancy','Orbit discrepancy','Spectral discrepancy']
for ax,title in zip(axes.flat,titles):
    ax.set_title(title,loc='left',fontweight='bold',fontsize=11);ax.set_xlabel('Optimizer updates (thousands)');ax.grid(alpha=.2)
axes[0,0].legend(ncol=3,fontsize=9);axes[0,0].set_ylabel('Normalized objective');axes[0,1].set_ylabel('Normalized objective')
for ax in [axes[0,2],*axes[1,:]]:ax.set_ylabel('32-vs-32 statistic x 1,000')
fig.suptitle('HiGen SBM: genuine held-out loss deterioration, different MMD dynamics\nW&B-verified snapshot: 11 Nov 2026, 11:55 CET | One training seed | R9 and R10 incomplete',fontsize=14)
fig.savefig(OUT/'live_dynamics.png',dpi=170);fig.savefig(OUT/'live_dynamics.pdf')
