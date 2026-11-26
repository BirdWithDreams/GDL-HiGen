"""Compare archived and alternative IMDB hierarchies and matched model outputs."""
import json
import lzma
from pathlib import Path
import pickle
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from utils.graph_diversity import structural_diversity

OUT=Path('reports/imdb-hierarchy-sensitivity')
BASE=Path('data/imdb/cache/imdb_binary120/156e72e4b6362d89')


def coarse_of(hg):
    coarse,leaf=hg.to_networkx(level='all',add_child_cluster=True)
    groups=[set(map(int,coarse.nodes[i]['child_nodes'])) for i in coarse]
    for i,group in enumerate(groups):coarse.nodes[i]['size']=len(group)
    assert sorted(v for group in groups for v in group)==sorted(leaf)
    return coarse,leaf,groups


def isomorphic(a,b):
    return nx.is_isomorphic(a,b,node_match=lambda x,y:x['size']==y['size'],
                            edge_match=lambda x,y:x['edge_weight']==y['edge_weight'])


def mean_sd(items):
    return {'mean':statistics.mean(items),'sample_sd':statistics.stdev(items)}


def main():
    phase=json.loads((OUT/'phase1.json').read_text())
    audit=json.loads((OUT/'dataset-audit.json').read_text())
    alt=Path(audit['cache_path'])
    ma=json.loads((BASE/'manifest.json').read_text());mb=json.loads((alt/'manifest.json').read_text())
    assert ma['source_ids']==mb['source_ids'] and ma['splits']==mb['splits']
    assert ma['resolved_max_num_nodes_all']==mb['resolved_max_num_nodes_all']==55
    rows=[]
    for i in ma['splits']['train']:
        with (BASE/f'hierarchy_{i:04d}_BFSDC.pickle').open('rb') as f:a=pickle.load(f)
        with (alt/f'hierarchy_{i:04d}_BFSDC.pickle').open('rb') as f:b=pickle.load(f)
        ca,la,ga=coarse_of(a);cb,lb,gb=coarse_of(b)
        assert len(la)==len(lb) and la.number_of_edges()==lb.number_of_edges()
        wa=sum(int(data['edge_weight']) for u,v,data in ca.edges(data=True) if u==v)
        wb=sum(int(data['edge_weight']) for u,v,data in cb.edges(data=True) if u==v)
        rows.append({'selection_index':i,'source_id':ma['source_ids'][i],
            'nodes':len(la),'edges':la.number_of_edges(),
            'isomorphic':isomorphic(ca,cb),
            'base':{'communities':len(ga),'sizes':sorted(map(len,ga)),
                    'modularity':nx.community.modularity(la,ga,weight=None),
                    'within_edges':wa,'between_edges':la.number_of_edges()-wa},
            'alt':{'communities':len(gb),'sizes':sorted(map(len,gb)),
                    'modularity':nx.community.modularity(lb,gb,weight=None),
                    'within_edges':wb,'between_edges':lb.number_of_edges()-wb}})
    source_summary={'train_graphs':len(rows),'nonisomorphic_count':sum(not r['isomorphic'] for r in rows),
        'nonisomorphic_source_ids':[r['source_id'] for r in rows if not r['isomorphic']],
        'base':{},'alt':{},'rows':rows}
    for variant in ('base','alt'):
        for k in ('communities','modularity','within_edges','between_edges'):
            source_summary[variant][k]=statistics.mean(r[variant][k] for r in rows)
        source_summary[variant]['community_sizes']=[v for r in rows for v in r[variant]['sizes']]
    (OUT/'full-training-hierarchies.json').write_text(json.dumps(source_summary,indent=2)+'\n')
    results={}
    for seed in (51101,52202,53303):
        results[str(seed)]={}
        for variant,root,expdir in (
            ('base',Path('reports/imdb-binary'),Path('exp/imdb_binary')),
            ('alt',OUT,Path('exp/imdb_hierarchy_sensitivity/sc0_7001'))):
            report=json.loads((root/f'seed{seed}-evaluation.json').read_text())
            run=expdir/'imdb_binary120'/f'-seed{seed}'
            with (run/'train_stats.p').open('rb') as f:stats=pickle.load(f)
            assert stats['optimizer_steps']==1260
            with lzma.open(run/'-generation60/gen_graphs_epoch_0000030.pickle.xz','rb') as f:
                generated=pickle.load(f)
            assert len(generated)==60
            diversity=structural_diversity([g[-1] for g in generated])
            props=report['generated']
            results[str(seed)][variant]={
                'degree_mmd2':report['mmd2_degree'],
                'clustering_mmd2':report['mmd2_clustering'],
                'nodes':report['generated_summary']['nodes_mean'],
                'node_count_wasserstein':report['node_count_wasserstein'],
                'mean_degree':report['generated_summary']['mean_degree'],
                'mean_clustering':report['generated_summary']['mean_clustering'],
                'density':report['density']['generated_mean'],
                'connectivity':report['generated_summary']['connectivity_fraction'],
                'community_count':statistics.mean(p['community_count'] for p in props),
                'community_modularity':statistics.mean(p['modularity'] for p in props),
                'community_largest':statistics.mean(p['largest_community_size'] for p in props),
                'valid_hierarchies':report['valid_count'],
                'invalid_samples':[v for v in report['validity'] if not v['valid']],
                'diversity':diversity,
                'optimizer_steps':stats['optimizer_steps'],
                'train_loss_first':float(stats['train_loss'][0]),
                'train_loss_last':float(stats['train_loss'][-1])}
    aggregate={}
    for variant in ('base','alt'):
        aggregate[variant]={}
        for k in ('degree_mmd2','clustering_mmd2','nodes','node_count_wasserstein',
                  'mean_degree','mean_clustering','density','connectivity','community_count',
                  'community_modularity','community_largest','valid_hierarchies'):
            aggregate[variant][k]=mean_sd([results[str(s)][variant][k] for s in (51101,52202,53303)])
    delta={}
    for k in ('degree_mmd2','clustering_mmd2','nodes','mean_degree','density'):
        delta[k]=mean_sd([results[str(s)]['alt'][k]-results[str(s)]['base'][k]
                          for s in (51101,52202,53303)])
    payload={'per_seed':results,'aggregate':aggregate,'paired_alt_minus_base':delta}
    (OUT/'results.json').write_text(json.dumps(payload,indent=2)+'\n')
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for axis,k,title in zip(axes,('degree_mmd2','clustering_mmd2','nodes'),
                             ('Degree MMD²','Clustering MMD²','Generated nodes')):
        for s in (51101,52202,53303):
            x=results[str(s)];axis.plot([0,1],[x['base'][k],x['alt'][k]],marker='o',label=str(s))
        axis.set_xticks([0,1],['SC0 2718','SC0 7001']);axis.set_title(title)
    axes[0].legend(title='Training seed');fig.tight_layout()
    fig.savefig(OUT/'paired-quality.png',dpi=180)
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    ax[0].boxplot([source_summary[v]['community_sizes'] for v in ('base','alt')],
                  tick_labels=['2718','7001']);ax[0].set_title('Training community sizes')
    ax[1].hist([r['alt']['modularity']-r['base']['modularity'] for r in rows],bins=15)
    ax[1].set_title('Per-source modularity difference (7001 − 2718)')
    fig.tight_layout();fig.savefig(OUT/'hierarchy-differences.png',dpi=180)
    print('Nonisomorphic',source_summary['nonisomorphic_count'],'/',len(rows))
    print(json.dumps({'aggregate':aggregate,'delta':delta},indent=2))

if __name__=='__main__':main()
