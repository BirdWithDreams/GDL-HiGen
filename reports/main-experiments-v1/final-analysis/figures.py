"""Static figures from existing saved records/graphs. Never invokes a model."""
import csv,json,lzma,pickle,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT));OUT=Path(__file__).resolve().parent;FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
D=json.loads((OUT/'analysis-data.json').read_text());R=D['records'];NAMES={'ws0':'WS p=0','ws01':'WS p=0.1','ws1':'WS p=1','ba':'BA','imdb-a':'IMDB A','imdb-b':'IMDB B'};CS=list(NAMES);COLORS=dict(zip(CS,['#0072B2','#009E73','#E69F00','#CC79A7','#0072B2','#D55E00']))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42,'savefig.bbox':'tight','figure.dpi':130})
def save(fig,name):
 for ext in ['png','pdf']:fig.savefig(FIG/(name+'.'+ext),dpi=220)
 plt.close(fig)
def rows(c,split='test',step=15000):return [r for r in R['rows'] if r['condition']==c and r['split']==split and r['step']==step]
def agg(c,k,split='test',step=15000):return next(a for a in R['aggregate'] if a['condition']==c and a['metric']==k and a['split']==split and a['step']==step)
def bars(ax,metric,conditions=CS):
 for i,c in enumerate(conditions):
  a=agg(c,metric);ax.bar(i,a['mean'],yerr=a['sample_sd'],color=COLORS[c],alpha=.65,capsize=3)
  vals=[r[metric] for r in rows(c)];ax.scatter(i+np.linspace(-.14,.14,3),vals,color='black',s=20,zorder=3)
 ax.set_xticks(range(len(conditions)),[NAMES[c] for c in conditions]);ax.grid(axis='y',alpha=.2)
# 1. Primary RQ1 with calibrated baselines.
fig,axs=plt.subplots(1,2,figsize=(11,4.2))
for ax,metric,title in zip(axs,['psd_mmd2_degree','psd_mmd2_clustering'],['Degree PSD MMD²','Clustering PSD MMD²']):
 bars(ax,metric,CS[:4]);ax.set_ylabel(title+' ↓')
 for method,marker,label in [('er_train_joint','x','Train-fitted ER'),('degree_switch_train','D','Degree-preserving switches'),('real_real','_','Train-only real/real')]:
  values=[next(a['mean'] for a in R['calibration_aggregate'] if a['cohort']==c and a['split']=='test' and a['method']==method and a['metric']==metric) for c in CS[:4]]
  ax.plot(range(4),values,ls=':',marker=marker,label=label,color={'er_train_joint':'#555555','degree_switch_train':'#882255','real_real':'#44AA99'}[method])
axs[0].legend(fontsize=8);fig.suptitle('Primary terminal checkpoint: mean ± sample SD of three runs; dots = seeds');fig.tight_layout();save(fig,'01-rq1-mmd-baselines')
# 2. Scalar fidelity: references marked at each condition.
fig,axs=plt.subplots(2,3,figsize=(12,7))
for ax,k,label in zip(axs.flat,['nodes_wasserstein_1','density_generated_mean','mean_degree_generated_mean','mean_clustering_generated_mean','triangles_generated_mean','exact_topology_classes'],['Node-count W1 (nodes) ↓','Mean density','Mean degree','Mean local clustering','Mean triangles / graph','Exact topology classes / 60']):
 bars(ax,k,CS[:4]);ax.set_ylabel(label)
 refkey=k.replace('_generated_mean','_reference_mean')
 if refkey!=k:
  ax.scatter(range(4),[rows(c)[0][refkey] for c in CS[:4]],marker='_',s=200,color='red',label='Held-out reference mean',zorder=4)
 if k=='exact_topology_classes':ax.axhline(60,color='gray',ls=':',lw=.7)
 ax.tick_params(axis='x',rotation=15)
axs[0,1].legend(fontsize=8);fig.suptitle('RQ1: size, topology and diversity are distinct diagnostics');fig.tight_layout();save(fig,'02-rq1-structural-fidelity')
# 3. Pairwise RQ2.
fig,axs=plt.subplots(2,3,figsize=(12,7))
for ax,k,label in zip(axs.flat,['psd_mmd2_degree','psd_mmd2_clustering','nodes_wasserstein_1','mean_clustering_generated_mean','density_generated_mean','hierarchy_valid_count'],['Degree PSD MMD² ↓','Clustering PSD MMD² ↓','Node W1 (nodes) ↓','Mean local clustering','Mean density','Weighted-hierarchy valid / 60']):
 for rank,seed in enumerate([51101,52202,53303]):
  vals=[next(r[k] for r in rows(c) if r['seed']==seed) for c in ['imdb-a','imdb-b']]
  ax.plot([0,1],vals,marker='o',label=str(seed),color=plt.get_cmap('tab10')(rank))
 ax.set_xticks([0,1],['A: 2718','B: 7001']);ax.set_ylabel(label);ax.grid(alpha=.2)
axs[0,0].legend(title='Matched training seed',fontsize=8);fig.suptitle('RQ2 paired terminal results: each line joins matched models, not paired graphs');fig.tight_layout();save(fig,'03-rq2-paired-results')
# 4. A/B delta trajectory. Validation only except terminal final panel.
fig,axs=plt.subplots(1,3,figsize=(12,4))
for ax,k,label in zip(axs,['psd_mmd2_clustering','psd_mmd2_degree','nodes_wasserstein_1'],['Δ clustering PSD MMD²','Δ degree PSD MMD²','Δ node W1 (nodes)']):
 for rank,seed in enumerate([51101,52202,53303]):
  points=[r for r in R['paired_B_minus_A'] if r['seed']==seed and r['split']=='validation'];ax.plot([r['step'] for r in points],[r[k] for r in points],marker='o',label=str(seed),color=plt.get_cmap('tab10')(rank))
 ax.axhline(0,color='black',lw=.8);ax.set(xlabel='Optimizer updates',ylabel=label,xticks=[5000,10000,15000]);ax.grid(alpha=.2)
axs[0].legend(fontsize=8);fig.suptitle('Secondary validation trajectories: B − A; negative means lower discrepancy');fig.tight_layout();save(fig,'04-rq2-delta-trajectories')
# 5. Secondary quality allconditions, sampleSD +individual points.
fig,axs=plt.subplots(2,3,figsize=(12,7))
for ax,c in zip(axs.flat,CS):
 for k,style,label in [('psd_mmd2_degree','-','Degree'),('psd_mmd2_clustering','--','Clustering')]:
  points=[agg(c,k,'validation',s) for s in [5000,10000,15000]]
  ax.errorbar([a['step'] for a in points],[a['mean'] for a in points],yerr=[a['sample_sd'] for a in points],marker='o',ls=style,capsize=3,label=label)
  for rank in range(3):ax.scatter([5000,10000,15000],[rows(c,'validation',s)[rank][k] for s in [5000,10000,15000]],s=12,alpha=.4)
 ax.set(title=NAMES[c],xlabel='Optimizer updates',ylabel='Validation PSD MMD² ↓',xticks=[5000,10000,15000]);ax.grid(alpha=.2)
axs[0,0].legend(fontsize=8);fig.suptitle('Secondary checkpoints: no best-checkpoint selection');fig.tight_layout();save(fig,'05-quality-trajectories')
# 6. Node and community distributions: empirical CDFs, graph/community units labeled.
fig,axs=plt.subplots(6,2,figsize=(11,16))
for rid,c in enumerate(CS):
 for rank,r in enumerate(rows(c)):
  for col,data in [(0,[x['nodes'] for x in D['samples'] if x['job']==r['job'] and x['step']==15000]),(1,[x['nodes'] for x in D['communities'] if x['job']==r['job'] and x['step']==15000])]:
   x=np.sort(data);axs[rid,col].step(x,np.arange(1,len(x)+1)/len(x),where='post',label=str(r['seed']),color=plt.get_cmap('tab10')(rank))
 source=[x for x in D['source'] if x['condition']==c and x['split']=='test']
 for col,data in [(0,[x['nodes'] for x in source]),(1,[size for x in source for size in x['community_sizes']])]:
  x=np.sort(data);axs[rid,col].step(x,np.arange(1,len(x)+1)/len(x),where='post',color='black',ls='--',label='Real test (SC0 '+('B' if c=='imdb-b' else 'A/default')+')')
  axs[rid,col].set(xlabel='Nodes per '+('graph' if col==0 else 'community'),ylabel='Empirical CDF',title=NAMES[c]+(' — graph units' if col==0 else ' — pooled community units'));axs[rid,col].grid(alpha=.2)
 axs[rid,0].legend(fontsize=7,loc='lower right')
fig.tight_layout();save(fig,'06-size-distributions')
# 7. Validity, weighted budgets, completion at the finite cap.
fig,axs=plt.subplots(1,3,figsize=(13,4.2))
for ax,k,label in zip(axs,['hierarchy_valid_count','root_budget_deficit_mean','binary_edges_mean'],['Weighted hierarchy valid / 60','Mean requested − realized edge mass','Mean binary edge count']):
 bars(ax,k);ax.set_ylabel(label);ax.tick_params(axis='x',rotation=25)
 if k=='binary_edges_mean':ax.scatter(range(6),[agg(c,'weighted_mass_mean')['mean'] for c in CS],marker='D',color='red',label='Mean realized weighted mass');ax.legend(fontsize=7)
fig.suptitle('Terminal outputs: basic validity/connectivity is 60/60 in every run');fig.tight_layout();save(fig,'07-validity-budget-weights')
# 8. Deterministically selected saved examples (median size, lowest-index tie).
fig,axs=plt.subplots(6,2,figsize=(9,16));selection=[]
manifest=json.loads((ROOT/'reports/main-experiments-v1/manifest.json').read_text())
for rid,c in enumerate(CS):
 r=rows(c)[0];run=ROOT/next(j['run_dir'] for j in manifest['jobs'].values() if j['job']==r['job']);identity=json.loads((run/'identity.json').read_text());cache=identity['source_cache']
 with open(Path(cache['folder'])/'raw_graphs.pickle','rb') as f:raw=pickle.load(f)
 positions=cache['manifest']['splits']['test'];median=np.median([len(raw[i]) for i in positions]);index=min(positions,key=lambda i:abs(len(raw[i])-median));real=raw[index]
 with lzma.open(run/'generation-step-00015000/generated.pickle.xz','rb') as f:graphs=pickle.load(f)
 med=np.median([len(g[-1]) for g in graphs]);gi=min(range(60),key=lambda i:abs(len(graphs[i][-1])-med));coarse,leaf=graphs[gi]
 colors={int(n):int(part) for part,d in coarse.nodes(data=True) for n in d['child_nodes']};binary=nx.Graph();binary.add_nodes_from(leaf.nodes());binary.add_edges_from((u,v) for u,v,d in leaf.edges(data=True) if d['edge_weight']>0)
 for col,g in enumerate([real,binary]):
  nx.draw_networkx(g,pos=nx.spring_layout(g,seed=2026,iterations=80),ax=axs[rid,col],with_labels=False,node_size=28,width=.45,edge_color='#999999',node_color=('#555555' if col==0 else [plt.get_cmap('tab10')(colors[int(n)]%10) for n in g]))
  axs[rid,col].set_title(f'{NAMES[c]}: '+(f'real source {cache["source_ids"][index]}' if col==0 else f'generated seed {r["seed"]}, sample {gi}')+f'\nn={len(g)}, e={g.number_of_edges()}, C={nx.average_clustering(g):.3f}',fontsize=9);axs[rid,col].axis('off')
 selection.append(dict(condition=c,source_id=cache['source_ids'][index],job=r['job'],generated_sample=gi,criterion='First training seed; median node-count sample, first tie; layout seed2026'))
fig.suptitle('Saved examples, not best samples; colors show generated communities',y=1.005);fig.tight_layout();save(fig,'08-saved-graph-examples');(OUT/'figure-example-selection.json').write_text(json.dumps(selection,indent=2)+'\n')
# 9. Learning curves (rolling250 train average; all60 fixed-target validation checks).
fig,axs=plt.subplots(6,2,figsize=(12,16))
for rid,c in enumerate(CS):
 for rank,r in enumerate(rows(c)):
  run=ROOT/next(j['run_dir'] for j in manifest['jobs'].values() if j['job']==r['job'])
  with (run/'history.csv').open() as f:h=list(csv.DictReader(f))
  loss=np.array([float(x['train_loss']) for x in h]);smoothed=np.convolve(loss,np.ones(250)/250,mode='valid');axs[rid,0].plot(np.arange(250,15001),smoothed,label=str(r['seed']),lw=1)
  val=[x for x in h if x['validation_loss']];axs[rid,1].plot([int(x['optimizer_step']) for x in val],[float(x['validation_loss']) for x in val],label=str(r['seed']),lw=1)
 for col in [0,1]:axs[rid,col].set(title=NAMES[c],xlabel='Optimizer updates',ylabel='Rolling250 training loss' if col==0 else 'Calibrated validation loss');axs[rid,col].grid(alpha=.2)
 axs[rid,0].legend(fontsize=7)
fig.tight_layout();save(fig,'09-learning-trajectories')
# 10. Gradient distributions: quantiles summarize correlated updates, not seed uncertainty.
fig,axs=plt.subplots(1,2,figsize=(13,5))
for i,c in enumerate(CS):
 rs=[r for r in D['training'] if r['condition']==c]
 for rank,r in enumerate(rs):
  x=i+(rank-1)*.15;axs[0].plot([x,x],[r['grad_median'],r['grad_p99']],color=COLORS[c]);axs[0].scatter(x,r['grad_median'],s=20,color=COLORS[c]);axs[0].scatter(x,r['grad_max'],s=25,marker='x',color='black')
 axs[1].bar(i,sum(r['gradient_gt_100'] for r in rs),color=COLORS[c])
axs[0].set_yscale('log');axs[0].set_ylabel('Pre-clipping norm: dot median; line to P99; × maximum');axs[1].set_ylabel('Updates with gradient norm >100 (three runs)')
for ax in axs:ax.set_xticks(range(6),[NAMES[c] for c in CS],rotation=20);ax.grid(axis='y',alpha=.2)
fig.tight_layout();save(fig,'10-gradient-stability')
print('Wrote',len(list(FIG.glob('*.png'))),'PNG and PDF figure pairs')
# 11. Scalar distributions retain heavy tails and do not pair sample indices.
fig,axs=plt.subplots(6,3,figsize=(13,16))
for rid,c in enumerate(CS):
 for col,(key,label) in enumerate([('density','Density (edge fraction)'),('mean_clustering','Mean local clustering'),('triangles','Triangles per graph')]):
  for rank,r in enumerate(rows(c)):
   vals=np.sort([x[key] for x in D['samples'] if x['job']==r['job'] and x['step']==15000]);axs[rid,col].step(vals,np.arange(1,len(vals)+1)/len(vals),where='post',label=str(r['seed']))
  vals=np.sort([x[key] for x in D['source'] if x['condition']==c and x['split']=='test']);axs[rid,col].step(vals,np.arange(1,len(vals)+1)/len(vals),where='post',color='black',ls='--',label='Real test')
  axs[rid,col].set(title=NAMES[c],xlabel=label,ylabel='Empirical CDF');axs[rid,col].grid(alpha=.2)
  if key=='triangles':axs[rid,col].set_xscale('symlog',linthresh=1)
 axs[rid,0].legend(fontsize=7)
fig.tight_layout();save(fig,'11-scalar-distributions')
print('Added scalar-distribution figure (11 PNG/PDF pairs total).')
