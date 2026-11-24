import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
p=Path('exp/plateau-investigation')
objective=json.loads((p/'plateau-objective-fixed/objective.json').read_text())
structure=json.loads((p/'structure_means.json').read_text())
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,3,figsize=(15,4.5),constrained_layout=True)
for split,color in [('train','#2377b4'),('validation','#df752b')]:
    rows=[r for r in objective if r['split']==split]
    axes[0].plot([r['epoch'] for r in rows],[r['mean_normalized_objective'] for r in rows],'-o',color=color,label=split.title())
axes[0].set(title='Objective on real graph prefixes',xlabel='Training epoch',ylabel='Normalized objective (log scale)',yscale='log')
axes[0].legend(frameon=False)
for axis,key,title in zip(axes[1:],['within_density','between_density'],['Density within communities','Density between communities']):
    rows=[r for r in structure if r['source']=='generated']
    axis.plot([r['epoch'] for r in rows],[r[key] for r in rows],'-o',color='#6f4ea0',label='Generated graphs')
    for split,color in [('train','#2377b4'),('validation','#df752b')]:
        row=next(r for r in structure if r['source']==split)
        axis.axhline(row[key],color=color,linestyle='--',label=split.title())
    axis.set(title=title,xlabel='Training epoch',ylabel='Mean edge density')
    axis.legend(frameon=False)
for axis in axes:
    axis.grid(alpha=.18)
fig.suptitle('SBM HiGen · saved-checkpoint plateau diagnostics',fontsize=15)
fig.savefig(p/'plateau_diagnostics.png',dpi=180)
fig.savefig(p/'plateau_diagnostics.pdf')
