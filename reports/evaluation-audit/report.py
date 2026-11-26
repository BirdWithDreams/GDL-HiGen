"""Tables/plots from audit outputs only. No model or original graph loading."""
import argparse
import csv
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(HERE / '.matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

LABELS = {'ws0':'WS p=0', 'ws01':'WS p=0.1', 'ws1':'WS p=1', 'ba':'BA', 'imdb':'IMDB A'}
METHODS = [('higen','HiGen epoch 30','#0072B2'), ('er_train_joint','ER','#D55E00'),
           ('degree_switch_train','Degree switches','#009E73'),
           ('real_real_disjoint_train','Disjoint real–real','#777777')]


def load_csv(path):
    rows = list(csv.DictReader(path.open()))
    for r in rows:
        for k, v in r.items():
            if v == '':r[k] = None
            else:
                try:r[k] = float(v)
                except ValueError:pass
    return rows


def table(headers, rows):
    return '| ' + ' | '.join(headers) + ' |\n|' + '|'.join(['---']*len(headers)) + '|\n' + ''.join('| ' + ' | '.join(map(str,r)) + ' |\n' for r in rows)


def pm(values, precision=4):
    a = np.asarray(values)
    return f'{a.mean():.{precision}f} ± {a.std(ddof=1):.{precision}f}' if len(a)>1 else f'{a.mean():.{precision}f}'


def main(results):
    models = load_csv(results/'higen-per-run.csv')
    baselines = load_csv(results/'baseline-per-seed.csv')
    calibration = load_csv(results/'real-real-per-resample.csv')
    sources = json.loads((results/'sources.json').read_text())
    summaries = json.loads((results/'summary.json').read_text())
    integrity = json.loads((results/'integrity.json').read_text())
    figure_dir = results/'plots';figure_dir.mkdir(exist_ok=True)
    primary = [r for r in models if r['scope']=='historical' and r['condition'] not in ['imdb-b','imdb-c','imdb-d']]
    def subset(ds, method):
        if method=='higen':return [r for r in primary if r['dataset']==ds]
        return [r for r in baselines+calibration if r['dataset']==ds and r['condition']==method]
    # Every individual training/simulation/resampling value is shown.
    fig, axes = plt.subplots(1,3,figsize=(15,4.8),layout='constrained')
    for ax, key, title in zip(axes,['mmd2_degree','mmd2_clustering','nodes_w1'],['Degree MMD²','Clustering MMD²','Node-count W1 (nodes)']):
        for m,(method,label,color) in enumerate(METHODS):
            for i,ds in enumerate(LABELS):
                values = [r[key] for r in subset(ds,method)]
                x = i + (m-1.5)*.18
                ax.errorbar(x,np.mean(values),yerr=np.std(values,ddof=1),fmt='o',color=color,capsize=3,ms=5,label=label if i==0 else None)
                ax.scatter(x+np.linspace(-.035,.035,len(values)),values,s=10,color=color,alpha=.5)
        ax.set_xticks(range(5),LABELS.values(),rotation=20);ax.set_title(title);ax.grid(axis='y',alpha=.2)
        ax.set_ylim(bottom=-.015 if 'mmd' in key else 0)
    axes[0].legend(fontsize=8)
    fig.suptitle('Epoch 30: historical MMD² scores use an indefinite kernel; see kernel audit\nMean ± sample SD; dots are replicates (model/baseline/resampling spreads have different meanings)',fontsize=11)
    fig.savefig(figure_dir/'calibrated-comparison.png',dpi=170);fig.savefig(figure_dir/'calibrated-comparison.pdf');plt.close(fig)

    # Distributions display all samples, with explicit pooling across runs for visualization only.
    model_detail = [json.loads(line) for line in (results/'runs.jsonl').read_text().splitlines()]
    fig, axes = plt.subplots(5,4,figsize=(15,15),layout='constrained')
    for i,ds in enumerate(LABELS):
        groups = [('Held-out real', [sources[ds]['all_source_properties'][j] for j in sources[ds]['splits']['test']], 'black')]
        groups.append(('HiGen: 3 seeds',sum([r['metrics']['per_graph'] for r in model_detail if r['scope']=='historical' and r['dataset']==ds and r['condition'] not in ['imdb-b','imdb-c','imdb-d']],[]),'#0072B2'))
        for method,label,color in METHODS[1:3]:
            records = []
            for p in sorted((results/'baselines'/ds).glob(f'{method}-*.pickle.json')):
                records.extend(json.loads(p.read_text())['metrics']['per_graph'])
            groups.append((label+': 5 seeds',records,color))
        for j,key in enumerate(['nodes','density','mean_clustering','triangles']):
            ax=axes[i,j]
            for label,records,color in groups:
                v=np.sort([r[key] for r in records]);ax.step(v,np.arange(1,len(v)+1)/len(v),where='post',label=label,color=color,alpha=.9)
            if i==0:ax.set_title({'nodes':'Node count','density':'Density','mean_clustering':'Mean local clustering','triangles':'Triangles per graph'}[key])
            if j==0:ax.set_ylabel(LABELS[ds]+'\nECDF')
            if key=='triangles':ax.set_xscale('symlog',linthresh=1)
            ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7)
    fig.suptitle('Binary topology distributions; model/baseline samples pooled only for visualization, not inference',fontsize=12)
    fig.savefig(figure_dir/'distribution-ecdfs.png',dpi=150);fig.savefig(figure_dir/'distribution-ecdfs.pdf');plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ds,label in LABELS.items():
        sub=[r for r in primary if r['dataset']==ds]
        axes[0].scatter([r['nodes_w1'] for r in sub],[r['mmd2_clustering'] for r in sub],label=label)
        axes[1].scatter([r['nodes_abs_mean_difference'] for r in models if r['dataset']==ds],[r['nodes_w1'] for r in models if r['dataset']==ds],label=label,alpha=.5,s=18)
    axes[0].set(xlabel='Node-count W1 (nodes)',ylabel='Clustering MMD²',title='Epoch-30 model seeds: descriptive association')
    lim=max(r['nodes_w1'] for r in models)*1.05
    axes[1].plot([0,lim],[0,lim],'k--',lw=1)
    axes[1].set(xlabel='Absolute difference of mean node counts',ylabel='Node-count W1 (nodes)',title='All checkpoints: matching means can hide size error')
    axes[0].legend(fontsize=8)
    for ax in axes:ax.grid(alpha=.2)
    fig.savefig(figure_dir/'size-diagnostics.png',dpi=170);plt.close(fig)

    fig,axes=plt.subplots(3,3,figsize=(13,10),layout='constrained')
    for i,cond in enumerate(['ws0','imdb-a','imdb-b']):
        sub=[r for r in models if r['scope']=='extended' and r['condition']==cond]
        ds='ws0' if cond=='ws0' else 'imdb'
        for j,key in enumerate(['mmd2_degree','mmd2_clustering','nodes_w1']):
            ax=axes[i,j]
            for seed in sorted(set(r['seed'] for r in sub)):
                values=sorted([r for r in sub if r['seed']==seed],key=lambda r:r['epoch'])
                ax.plot([r['epoch'] for r in values],[r[key] for r in values],'.-',label=str(int(seed)))
            real=[r[key] for r in subset(ds,'real_real_disjoint_train')]
            ax.axhspan(*np.quantile(real,[.05,.95]),color='gray',alpha=.2,label='Real-real 5–95% spread')
            ax.set_title(cond+' / '+key);ax.set_xlabel('Epoch');ax.grid(alpha=.2)
            if j==0:ax.legend(fontsize=7)
    fig.suptitle('All available extended checkpoints; no quality-based selection; repeated checkpoints are correlated')
    fig.savefig(figure_dir/'extended-trajectories.png',dpi=150);plt.close(fig)

    if (results/'kernel-gram-diagnostics.csv').exists():
        eig=load_csv(results/'kernel-gram-diagnostics.csv')
        fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
        for j,kind in enumerate(['degree','clustering']):
            ax=axes[j]
            for i,ds in enumerate(LABELS):
                vals=[r['minimum_eigenvalue'] for r in eig if r['dataset']==ds and r['kind']==kind]
                ax.scatter(i+np.linspace(-.15,.15,len(vals)),vals,s=8,alpha=.5)
            ax.axhline(0,color='black',lw=1);ax.set_xticks(range(5),LABELS.values(),rotation=20)
            ax.set(title=kind+' kernel',ylabel='Minimum Gram-matrix eigenvalue');ax.grid(alpha=.2)
        fig.suptitle('Negative eigenvalues: historical Gaussian squared-TV kernel is not positive semidefinite')
        fig.savefig(figure_dir/'kernel-definiteness.png',dpi=170);plt.close(fig)

    comparison=[]
    for ds,label in LABELS.items():
        for method,name,_ in METHODS:
            sub=subset(ds,method)
            comparison.append([label,name,pm([r['mmd2_degree'] for r in sub]),pm([r['mmd2_clustering'] for r in sub]),pm([r['nodes_w1'] for r in sub],2)])
    (results/'comparison.md').write_text(table(['Dataset','Method','Degree MMD²','Clustering MMD²','Node W1'],comparison))
    # Expanded scalar and all IMDB swap summaries remain explicit, not hidden behind averages.
    scalar=[]
    for cond in dict.fromkeys(r['condition'] for r in models if r['scope']=='historical'):
        sub=[r for r in models if r['scope']=='historical' and r['condition']==cond]
        scalar.append([cond]+[pm([r[k] for r in sub],3) for k in ['nodes_generated_mean','nodes_w1','density_generated_mean','density_w1','mean_degree_generated_mean','mean_clustering_generated_mean','triangles_generated_mean','triangles_w1']])
    (results/'scalar-comparison.md').write_text(table(['Condition','Mean N','Node W1','Density','Density W1','Mean degree','Mean clustering','Triangles','Triangle W1'],scalar))
    overlap=[]
    for ds,label in LABELS.items():
        s=sources[ds];stats=s['all_source_properties'];test=[stats[j] for j in s['splits']['test']]
        overlap.append([label,f'{min(r["nodes"] for r in stats)}–{max(r["nodes"] for r in stats)}',f'{np.mean([r["nodes"] for r in test]):.2f}',
                        s['cohort_diversity']['classes'],s['split_diversity']['train']['classes'],s['split_diversity']['test']['classes'],s['test_structures_seen_in_train']])
    (results/'source-comparison.md').write_text(table(['Dataset','Source N range','Test mean N','Cohort topologies /120','Train topologies /84','Test topologies /24','Test graphs isomorphic to train /24'],overlap))
    # Additional diagnostic acceptance and integrity summaries.
    switches={}
    for ds in LABELS:
        diagnostics=[]
        for p in (results/'baselines'/ds).glob('degree_switch_train-*.pickle.json'):
            diagnostics.extend(json.loads(p.read_text())['training_source_draws'])
        switches[ds]=dict(samples=len(diagnostics),zero_acceptance=sum(r['accepted']==0 for r in diagnostics),
                          mean_acceptance_fraction=float(np.mean([r['accepted']/r['attempts'] if r['attempts'] else 0 for r in diagnostics])),
                          mean_changed_edge_fraction=float(np.mean([r['changed_edge_fraction'] for r in diagnostics])))
    diagnostic=dict(switching=switches,
                    historical_hierarchy_valid=sum(r['hierarchy_valid_count'] for r in models if r['scope']=='historical'),
                    historical_samples=60*sum(r['scope']=='historical' for r in models),
                    extended_hierarchy_valid=sum(r['hierarchy_valid_count'] for r in models if r['scope']=='extended'),
                    extended_samples=60*sum(r['scope']=='extended' for r in models),
                    all_binary_basic_valid=sum(r['basic_valid_count'] for r in models),
                    all_samples=sum(r['generated_count'] for r in models),
                    seconds=integrity['seconds'])
    (results/'diagnostics.json').write_text(json.dumps(diagnostic,indent=2)+'\n')
    print(json.dumps(diagnostic,indent=2))
    print((results/'comparison.md').read_text())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',default=str(HERE/'results-v2'))
    args=parser.parse_args()
    target=Path(args.results).resolve()
    if not target.is_relative_to(HERE):parser.error('Results must be inside evaluation-audit')
    main(target)
