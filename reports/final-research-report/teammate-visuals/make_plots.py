"""Visual explanations from archived source graphs/results; no graph generation."""
import json,pickle
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
specs=[('WS: regular ring','p000','data/ws/ws120_n30_k4_p000/e60ed6fa4d05819b'),
       ('WS: partly rewired','p010','data/ws/ws120_n30_k4_p010/7ce784da8f42f988'),
       ('WS: fully rewired','p100','data/ws/ws120_n30_k4_p100/ee84fa57670cc469'),
       ('BA: hubs','BA','data/ba/ba120_n30_m2/3124433ea041b3e0'),
       ('IMDB: collaborations','IMDB','data/imdb/cache/imdb_binary120/156e72e4b6362d89')]
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})
colors=['#385a7c','#398580','#be8240','#86618d','#62666c']
fig,axes=plt.subplots(1,5,figsize=(18,4.8));metadata=[]
for ax,(name,key,path),color in zip(axes,specs,colors):
 cache=ROOT/path;m=json.loads((cache/'manifest.json').read_text())
 with (cache/'raw_graphs.pickle').open('rb') as f:graphs=pickle.load(f)
 index=m['splits']['train'][0]
 if key=='IMDB':
  candidates=sorted(m['splits']['train'],key=lambda i:(abs(len(graphs[i])-30),i));nearest=abs(len(graphs[candidates[0]])-30)
  candidates=sorted([i for i in candidates if abs(len(graphs[i])-30)==nearest],key=lambda i:(graphs[i].number_of_edges(),i));index=candidates[len(candidates)//2]
 g=graphs[index];degrees=dict(g.degree());maxdeg=max(degrees.values());pos=nx.circular_layout(g) if key.startswith('p') else nx.spring_layout(g,seed=42,iterations=150)
 nx.draw_networkx_edges(g,pos,ax=ax,alpha=.45,width=1.0,edge_color=color)
 nx.draw_networkx_nodes(g,pos,ax=ax,node_color=color,node_size=[15+65*degrees[v]/maxdeg for v in g],edgecolors='white',linewidths=.5)
 ax.set_title(name+'\n'+({'p000':'p = 0','p010':'p = 0.1','p100':'p = 1','BA':'n = 30, m = 2','IMDB':'one archived training graph'}[key]),fontsize=12)
 ax.text(.5,-.05,f'{len(g)} nodes · {g.number_of_edges()} edges\nMean clustering: {nx.average_clustering(g):.2f}',transform=ax.transAxes,ha='center',va='top',fontsize=10)
 ax.set_axis_off();metadata.append({'condition':key,'cache':path,'selection_index':index,'source_id':m.get('source_ids',list(range(len(graphs))))[index]})
fig.suptitle('What graph structures did we ask HiGen to learn?',fontsize=17,y=.98)
fig.text(.5,.025,'Existing source examples, not HiGen outputs. Node size indicates degree within each panel. Examples illustrate structure; they do not summarize each dataset.',ha='center',fontsize=10)
fig.subplots_adjust(top=.72,bottom=.22,wspace=.12)
fig.savefig(OUT/'graph-families.png',dpi=200,bbox_inches='tight');fig.savefig(OUT/'graph-families.pdf',bbox_inches='tight');plt.close(fig)
ws=json.loads((ROOT/'reports/ws-multiseed-2026-11-13/aggregate.json').read_text());ba=json.loads((ROOT/'reports/ba-multiseed-2026-11-13/aggregate.json').read_text());im=json.loads((ROOT/'reports/imdb-binary/aggregate.json').read_text())
data=[ws['p000'],ws['p010'],ws['p100'],ba,im];labels=['WS p=0','WS p=0.1','WS p=1','BA','IMDB-BINARY']
fig,axes=plt.subplots(1,2,figsize=(13,5.5))
for ax,key,title in zip(axes,['degree_mmd2','clustering_mmd2'],['Degree distribution discrepancy','Clustering distribution discrepancy']):
 means=[d[key]['mean'] for d in data];sd=[d[key]['sample_sd'] for d in data]
 ax.bar(np.arange(5),means,yerr=sd,color=colors,capsize=5,width=.65,error_kw={'linewidth':1.3})
 for i,x in enumerate(means):ax.text(i,x+sd[i]+.02,f'{x:.3f}',ha='center',fontsize=10)
 ax.set_xticks(np.arange(5),labels,rotation=15);ax.set_ylim(0,.95);ax.set_ylabel('MMD² (lower is better)');ax.set_title(title);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
fig.suptitle('How closely did HiGen reproduce their structural distributions?',fontsize=15)
fig.text(.5,.02,'Means ± sample SD across 3 training seeds · 60 generated graphs/model · 24 real test graphs/condition\nCross-family differences also involve size, density and capacity; these plots do not isolate a single causal property.',ha='center',fontsize=10)
fig.tight_layout(rect=[0,.13,1,.94]);fig.savefig(OUT/'mmd-comparison.png',dpi=200,bbox_inches='tight');fig.savefig(OUT/'mmd-comparison.pdf',bbox_inches='tight')
(OUT/'source-examples.json').write_text(json.dumps(metadata,indent=2)+'\n')
print(OUT)
