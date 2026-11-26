"""Read-only paired IMDB triangle, edge-budget and generated-topology audit."""
import csv
import hashlib
import json
import lzma
import pickle
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from utils.structural_metrics import binary_projection

OUT=Path('reports/imdb-hierarchy-mechanism')
PREV=Path('reports/imdb-hierarchy-sensitivity')
BASE=Path('data/imdb/cache/imdb_binary120/156e72e4b6362d89')
ALT=Path(json.loads((PREV/'dataset-audit.json').read_text())['cache_path'])
SEEDS=(51101,52202,53303)


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def triangles_by_partition(leaf):
    groups={int(v):int(data['part_id_of_node']) for v,data in leaf.nodes(data=True)}
    total=within=two=three=0
    # Ordered adjacency intersection counts each undirected triangle once.
    for u in leaf:
        for v in leaf.neighbors(u):
            if v<=u:continue
            for w in set(leaf.neighbors(u)).intersection(leaf.neighbors(v)):
                if w<=v:continue
                total+=1
                distinct=len({groups[u],groups[v],groups[w]})
                if distinct==1:within+=1
                elif distinct==2:two+=1
                else:three+=1
    assert total==sum(nx.triangles(leaf).values())//3
    return {'triangles_total':total,'triangles_within':within,'triangles_two_communities':two,
            'triangles_three_communities':three,
            'triangles_crossing':two+three,
            'triangle_crossing_fraction':(two+three)/total if total else 0.0}


def budget(leaf,coarse):
    groups={int(v):int(data['part_id_of_node']) for v,data in leaf.nodes(data=True)}
    pair=Counter()
    for u,v,data in leaf.edges(data=True):
        assert data['edge_weight']==1
        pair[tuple(sorted((groups[u],groups[v])))]+=1
    expected={tuple(sorted((int(u),int(v)))):int(data['edge_weight'])
              for u,v,data in coarse.edges(data=True)}
    assert dict(pair)==expected
    internal=sum(value for (a,b),value in pair.items() if a==b)
    external=sum(value for (a,b),value in pair.items() if a!=b)
    between=[v for (a,b),v in pair.items() if a!=b]
    return {'internal_edges':internal,'external_edges':external,
            'internal_share':internal/(internal+external),'external_share':external/(internal+external),
            'nonzero_community_pairs':len(between),'mean_nonzero_pair_budget':float(np.mean(between)) if between else 0.,
            'max_pair_budget':max(between,default=0),
            'pair_budget_herfindahl':sum((v/external)**2 for v in between) if external else 0.,
            'internal_budget_max':max((v for (a,b),v in pair.items() if a==b),default=0),
            'all_pair_budgets':sorted(pair.values())}


def hierarchy_stats(path):
    with path.open('rb') as stream:hg=pickle.load(stream)
    coarse,leaf=hg.to_networkx(level='all',add_child_cluster=True)
    children=[set(map(int,coarse.nodes[v]['child_nodes'])) for v in coarse]
    assert sorted(v for block in children for v in block)==sorted(leaf)
    assert all(int(leaf.nodes[v]['part_id_of_node'])==i for i,block in enumerate(children) for v in block)
    out={'community_count':len(children),'community_sizes':sorted(map(len,children)),
         'community_size_max':max(map(len,children)),
         'modularity':float(nx.community.modularity(leaf,children,weight=None)),
         'nodes':len(leaf),'edges':leaf.number_of_edges()}
    out.update(triangles_by_partition(leaf));out.update(budget(leaf,coarse))
    return out,leaf


def generated_stats(graph):
    g=binary_projection(graph)
    t=sum(nx.triangles(g).values())//3
    clustering=nx.average_clustering(g,weight=None)
    transitivity=nx.transitivity(g)
    return {'nodes':len(g),'edges':g.number_of_edges(),'triangles':t,
            'clustering':clustering,'transitivity':transitivity,
            'triangles_per_node':t/len(g),
            'density':nx.density(g)}


def summarize(rows,keys):
    return {k:{'mean':float(np.mean([r[k] for r in rows])),
               'median':float(np.median([r[k] for r in rows])),
               'sum':float(np.sum([r[k] for r in rows]))} for k in keys}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    ma=json.loads((BASE/'manifest.json').read_text());mb=json.loads((ALT/'manifest.json').read_text())
    assert ma['source_ids']==mb['source_ids'] and ma['splits']==mb['splits']
    assert ma['resolved_max_num_nodes_all']==mb['resolved_max_num_nodes_all']==55
    assert sha(BASE/'raw_graphs.pickle')==sha(ALT/'raw_graphs.pickle')
    prior=json.loads((PREV/'full-training-hierarchies.json').read_text())
    prior_by_index={r['selection_index']:r for r in prior['rows']}
    rows=[]
    for i in ma['splits']['train']:
        a,ga=hierarchy_stats(BASE/f'hierarchy_{i:04d}_BFSDC.pickle')
        b,gb=hierarchy_stats(ALT/f'hierarchy_{i:04d}_BFSDC.pickle')
        assert a['nodes']==b['nodes'] and a['edges']==b['edges']
        assert a['triangles_total']==b['triangles_total']
        # Both leaves preserve the same original topology, up to ordering.
        assert nx.vf2pp_is_isomorphic(binary_projection(ga),binary_projection(gb))
        old=prior_by_index[i]
        assert a['internal_edges']==old['base']['within_edges']
        assert b['internal_edges']==old['alt']['within_edges']
        assert a['community_count']==old['base']['communities']
        assert b['community_count']==old['alt']['communities']
        changes={k: b[k]-a[k] for k in ('community_count','community_size_max','modularity',
          'internal_edges','external_edges','internal_share','external_share','triangles_within',
          'triangles_two_communities','triangles_three_communities','triangles_crossing',
          'triangle_crossing_fraction','nonzero_community_pairs','mean_nonzero_pair_budget',
          'max_pair_budget','pair_budget_herfindahl','internal_budget_max')}
        rows.append({'selection_index':i,'source_id':ma['source_ids'][i],
          'coarse_nonisomorphic':not old['isomorphic'],'nodes':a['nodes'],
          'edges':a['edges'],'triangles_total':a['triangles_total'],
          'base':a,'alt':b,'delta_alt_minus_base':changes})
    (OUT/'paired-per-source.json').write_text(json.dumps(rows,indent=2)+'\n')
    keys=list(rows[0]['delta_alt_minus_base'])
    with (OUT/'paired-per-source.csv').open('w',newline='') as f:
        fields=['selection_index','source_id','coarse_nonisomorphic','nodes','edges','triangles_total']
        fields += [f'base_{k}' for k in keys]+[f'alt_{k}' for k in keys]+[f'delta_{k}' for k in keys]
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:
            item={k:r[k] for k in fields[:6]}
            for k in keys:
                item[f'base_{k}']=r['base'][k];item[f'alt_{k}']=r['alt'][k]
                item[f'delta_{k}']=r['delta_alt_minus_base'][k]
            w.writerow(item)
    subsets={'all':rows,'nonisomorphic':[r for r in rows if r['coarse_nonisomorphic']],
             'coarse_isomorphic':[r for r in rows if not r['coarse_nonisomorphic']]}
    summary={'cache_identity':{'base':str(BASE),'alt':str(ALT),
      'source_ids_identical':True,'splits_identical':True,'raw_pickle_sha256_identical':True,
      'capacity':55,'train_count':len(rows)},'source':{}}
    for name,sub in subsets.items():
        summary['source'][name]={'count':len(sub),
          'base':summarize([r['base'] for r in sub],['community_count','community_size_max',
             'internal_edges','external_edges','internal_share','modularity','triangles_total',
             'triangles_within','triangles_two_communities','triangles_three_communities',
             'triangles_crossing','triangle_crossing_fraction','nonzero_community_pairs',
             'mean_nonzero_pair_budget','max_pair_budget','pair_budget_herfindahl']),
          'alt':summarize([r['alt'] for r in sub],['community_count','community_size_max',
             'internal_edges','external_edges','internal_share','modularity','triangles_total',
             'triangles_within','triangles_two_communities','triangles_three_communities',
             'triangles_crossing','triangle_crossing_fraction','nonzero_community_pairs',
             'mean_nonzero_pair_budget','max_pair_budget','pair_budget_herfindahl']),
          'delta':summarize([r['delta_alt_minus_base'] for r in sub],keys),
          'changed_counts':{k:sum(r['delta_alt_minus_base'][k]!=0 for r in sub) for k in keys},
          'top_abs_triangle_crossing_changes':[
              {'source_id':r['source_id'],'delta':r['delta_alt_minus_base']['triangles_crossing'],
               'triangles_total':r['triangles_total']}
              for r in sorted(sub,key=lambda r:abs(r['delta_alt_minus_base']['triangles_crossing']),reverse=True)[:10]]}
    generated={}
    for seed in SEEDS:
        generated[str(seed)]={}
        for label,root in [('base',Path('exp/imdb_binary')),
                           ('alt',Path('exp/imdb_hierarchy_sensitivity/sc0_7001'))]:
            path=root/'imdb_binary120'/f'-seed{seed}'/'-generation60/gen_graphs_epoch_0000030.pickle.xz'
            with lzma.open(path,'rb') as f:graphs=pickle.load(f)
            assert len(graphs)==60
            records=[generated_stats(levels[-1]) for levels in graphs]
            generated[str(seed)][label]={'artifact':str(path),
                'artifact_sha256':sha(path),'graphs':records,
                'summary':summarize(records,list(records[0]))}
    summary['generated']=generated
    metrics=['triangles','triangles_per_node','clustering','transitivity','nodes','edges','density']
    summary['generated_across_seed_means']={}
    for label in ('base','alt'):
        summary['generated_across_seed_means'][label]={k:{
            'mean':float(np.mean([generated[str(seed)][label]['summary'][k]['mean'] for seed in SEEDS])),
            'sample_sd':float(np.std([generated[str(seed)][label]['summary'][k]['mean'] for seed in SEEDS],ddof=1))}
            for k in metrics}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for ax,key,title in zip(axes,
      ('triangles_crossing','internal_edges','nonzero_community_pairs'),
      ('Cross-community triangles','Within-community edges','Nonzero community pairs')):
        vals=[[r['delta_alt_minus_base'][key] for r in subsets[name]]
              for name in ('nonisomorphic','coarse_isomorphic')]
        ax.boxplot(vals,tick_labels=['14 noniso','70 iso'])
        ax.axhline(0,color='gray',linewidth=.8);ax.set_title(title+' (7001 − 2718)')
    fig.tight_layout();fig.savefig(OUT/'paired-source-changes.png',dpi=180)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,key,title in zip(axes,('triangles','clustering'),('Generated triangles','Generated mean clustering')):
        for seed in SEEDS:
            vals=[generated[str(seed)][v]['summary'][key]['mean'] for v in ('base','alt')]
            ax.plot([0,1],vals,marker='o',label=str(seed))
        ax.set_xticks([0,1],['2718','7001']);ax.set_title(title)
    axes[0].legend(title='Training seed');fig.tight_layout()
    fig.savefig(OUT/'generated-structure.png',dpi=180)
    print('source',summary['source']['all']['count'],'noniso',summary['source']['nonisomorphic']['count'])
    print('triangle totals verified identical for all paired sources')
    for key in ('triangles_crossing','internal_edges','nonzero_community_pairs'):
        print(key,'mean delta',summary['source']['all']['delta'][key]['mean'])
    print('generated across seed means',summary['generated_across_seed_means'])

if __name__=='__main__':main()
