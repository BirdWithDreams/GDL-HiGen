"""Audit IMDB models and write per-seed metrics, density/size plots, and comparisons."""
import csv
import hashlib
from importlib.metadata import distributions
import json
import lzma
from pathlib import Path
import pickle
import platform
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from utils.graph_diversity import structural_diversity
from utils.structural_metrics import compare_graph_sets


ROOT=Path('reports/imdb-binary')


def load(path):
    with (lzma.open(path,'rb') if str(path).endswith('.xz') else open(path,'rb')) as f:return pickle.load(f)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__=='__main__':
    protocol=json.loads((ROOT/'protocol.json').read_text());audit=json.loads((ROOT/'dataset-audit.json').read_text())
    manifest=json.loads((ROOT/'manifest.json').read_text());commands=json.loads((ROOT/'commands.json').read_text())
    raw=load(Path(audit['cache_path'])/'raw_graphs.pickle');ids=manifest['source_ids']
    ref=[raw[i] for i in manifest['splits']['test']]
    fitting_stats={(len(raw[i]),raw[i].number_of_edges()) for i in manifest['splits']['train']}
    rows=[];details={};initial=[]
    for run in protocol['runs']:
        seed=run['training_seed'];name=f'seed{seed}';directory=Path(run['run_dir']);output=directory/'-generation60'
        e=json.loads((ROOT/f'{name}-evaluation.json').read_text());stats=load(directory/'train_stats.p')
        assert stats['optimizer_steps']==1260 and len(stats['epoch_mean_loss'])==30
        initial.append(stats['initial_materialized_parameter_sha256'])
        p=json.loads((directory/'data_provenance.json').read_text())
        assert p==json.loads((output/'data_provenance.json').read_text())
        assert p['cache_id']==audit['cache_id']
        for split,indices in manifest['splits'].items():
            assert p[split]==[f'imdb_binary120_source{ids[i]:04d}' for i in indices]
        assert p['generation_statistics_fit_ids']==p['train']
        assert e['reference_ids']==manifest['splits']['test'] and e['generated_count']==60 and e['reference_count']==24
        a=json.loads((output/'sampling_rng_audit.json').read_text());b=a['batches']
        assert a['sampling_seed']==run['sampling_seed'] and len(b)==60
        assert len({x['torch_rng_before'] for x in b})==60
        assert all(b[i]['torch_rng_after']==b[i+1]['torch_rng_before'] for i in range(59))
        path=output/'gen_graphs_epoch_0000030.pickle.xz';before=sha(path);weighted=load(path)
        leaves=[g[-1] for g in weighted];metrics=compare_graph_sets(ref,leaves)
        assert all(e[k]==v for k,v in metrics.items())
        diversity=structural_diversity(leaves);assert sha(path)==before
        trace=json.loads((output/'generation_size_trace.json').read_text())['samples']
        assert all((s['sampled_leaf_nodes'],s['sampled_leaf_weight_sum']) in fitting_stats for s in trace)
        g=e['generated_summary']
        row={'training_seed':seed,'sampling_seed':run['sampling_seed'],'degree_mmd2':e['mmd2_degree'],
             'clustering_mmd2':e['mmd2_clustering'],'nodes_mean':g['nodes_mean'],'nodes_sd_within_run':g['nodes_std'],
             'nodes_min':g['nodes_min'],'nodes_max':g['nodes_max'],'node_count_w1':e['node_count_wasserstein'],
             'mean_degree':g['mean_degree'],'mean_density':e['density']['generated_mean'],
             'mean_clustering':g['mean_clustering'],'connectivity_fraction':g['connectivity_fraction'],
             'valid_hierarchies':e['valid_count'],'binary_edges_mean':float(np.mean([x['edges'] for x in e['generated']])),
             'weighted_mass_mean':float(np.mean([sum(d['edge_weight'] for _,_,d in x.edges(data=True)) for x in leaves])),
             'max_edge_weight':max(d['edge_weight'] for x in leaves for _,_,d in x.edges(data=True)),
             'topology_classes':diversity['exact_binary_isomorphism_classes'],
             'greedy_community_count':float(np.mean([x['community_count'] for x in e['generated']])),
             'greedy_largest_community':float(np.mean([x['largest_community_size'] for x in e['generated']])),
             'greedy_modularity':float(np.mean([x['modularity'] for x in e['generated']])),
             'unique_labeled_weighted':diversity['unique_labeled_weighted'],
             'mean_abs_sampled_size_error':float(np.mean([abs(s['realized_nodes_per_level'][-1]-s['sampled_leaf_nodes']) for s in trace])),
             'epoch1_loss':stats['epoch_mean_loss'][0],'epoch30_loss':stats['epoch_mean_loss'][-1],
             'optimizer_steps':stats['optimizer_steps'],'training_seconds':stats['training_seconds'],
             'train_process_seconds':next(c['seconds'] for c in commands if c['log']==name+'-train.log'),
             'generation_process_seconds':next(c['seconds'] for c in commands if c['log']==name+'-generate.log')}
        rows.append(row);details[name]={'row':row,'diversity':diversity,'epoch_losses':stats['epoch_mean_loss'],
                                      'node_count_distribution':g['node_count_distribution'],'density_distribution':e['density']['generated'],
                                      'weighted_sha256':before,'initial_parameter_sha256':initial[-1],
                                      'checkpoint_sha256':sha(directory/'model_snapshot_0000030.pth'),
                                      'rng_continuous':True,'generation_statistics_train_only':True,
                                      'metrics_recomputed_exactly':True}
        for src,suffix in [(directory/'config.yaml','checkpoint-config.yaml'),(directory/'data_provenance.json','data-provenance.json'),
                           (output/'sampling_rng_audit.json','rng-audit.json'),(output/'generation_size_trace.json','size-trace.json')]:
            shutil.copy(src,ROOT/f'{name}-{suffix}')
    assert len(set(initial))==3
    fields=('degree_mmd2','clustering_mmd2','nodes_mean','mean_degree','mean_density','mean_clustering',
            'node_count_w1','connectivity_fraction','topology_classes','mean_abs_sampled_size_error')
    aggregate={k:{'mean':float(np.mean([r[k] for r in rows])),'sample_sd':float(np.std([r[k] for r in rows],ddof=1))} for k in fields}
    with (ROOT/'per-seed.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (ROOT/'aggregate.json').write_text(json.dumps(aggregate,indent=2)+'\n')
    (ROOT/'per-run-details.json').write_text(json.dumps(details,indent=2)+'\n')
    protected=json.loads((ROOT/'historical-sha256.json').read_text());assert all(sha(p)==v for p,v in protected.items())
    (ROOT/'historical-preservation.json').write_text(json.dumps({'files_verified':len(protected),'all_unchanged':True},indent=2)+'\n')
    (ROOT/'environment.txt').write_text('\n'.join(sorted(f'{d.metadata["Name"]}=={d.version}' for d in distributions()))+'\n')
    (ROOT/'platform.txt').write_text(sys.version+'\n'+platform.platform()+'\n')
    plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False})
    fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    axes[0].scatter([len(g) for g in raw],[g.number_of_edges() for g in raw],alpha=.55)
    axes[0].set(xlabel='Selected source nodes',ylabel='Undirected edges',title='Unfiltered 120-graph selection')
    for ax,field,title in [(axes[1],'nodes_mean','Graph-size empirical CDF'),(axes[2],'mean_density','Binary density empirical CDF')]:
        vals=[len(g) for g in ref] if field=='nodes_mean' else [nx.density(g) for g in ref]
        ax.step(sorted(vals),np.arange(1,len(vals)+1)/len(vals),'k--',where='post',label='Test (24)')
        for name,d in details.items():
            if field=='nodes_mean':
                distribution=d['node_count_distribution'];x=sorted(map(int,distribution));y=np.cumsum([distribution[str(v)] for v in x])
            else:
                x=sorted(d['density_distribution']);y=np.arange(1,len(x)+1)/len(x)
            ax.step(x,y,where='post',label=name)
        ax.set(xlabel='Nodes' if field=='nodes_mean' else 'Density',ylabel='CDF',title=title);ax.legend(fontsize=7)
    fig.savefig(ROOT/'size_density.png',dpi=180);plt.close(fig)
    ws=json.loads(Path('reports/ws-multiseed-2026-11-13/aggregate.json').read_text());ba=json.loads(Path('reports/ba-multiseed-2026-11-13/aggregate.json').read_text())
    groups=[ws['p000'],ws['p010'],ws['p100'],ba,aggregate]
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for ax,field in zip(axes,('degree_mmd2','clustering_mmd2')):
        ax.errorbar(range(5),[g[field]['mean'] for g in groups],yerr=[g[field]['sample_sd'] for g in groups],fmt='o',capsize=5)
        ax.scatter(4+np.array([-.07,0,.07]),[r[field] for r in rows],marker='x',color='red')
        ax.set(xticks=range(5),xticklabels=['WS0','WS.1','WS1','BA','IMDB'],ylabel=field+' ↓')
    fig.suptitle('Cross-dataset comparison · mean ± sample SD · no causal family attribution')
    fig.savefig(ROOT/'comparison.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4),constrained_layout=True)
    for name,d in details.items():ax.plot(np.arange(1,31)*42,d['epoch_losses'],label=name)
    ax.set(xlabel='Optimizer updates',ylabel='Epoch mean training NLL');ax.legend()
    fig.savefig(ROOT/'training.png',dpi=180);plt.close(fig)
    print(json.dumps({'aggregate':aggregate,'per_seed':rows},indent=2))
