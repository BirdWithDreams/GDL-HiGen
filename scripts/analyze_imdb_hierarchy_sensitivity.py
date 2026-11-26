"""Training-only SC0 seed screen; no historical cache writes."""
import contextlib
import io
import json
import pickle
from pathlib import Path

import networkx as nx
import numpy as np
from sklearn.metrics import adjusted_rand_score

from utils.dataset.graph_corsening import best_spectral_partition

CACHE=Path('data/imdb/cache/imdb_binary120/156e72e4b6362d89')
OUT=Path('reports/imdb-hierarchy-sensitivity')
BASE=2718
ALTS=(7001,7002)


def partition(g, seed):
    n=len(g)
    lo=max(2,int(np.sqrt(n)*.7));hi=min(n,int(np.sqrt(n)*1.3))
    with contextlib.redirect_stdout(io.StringIO()):
        labels=best_spectral_partition(g,lo,hi,random_state=seed)
    blocks=[set(v for v in g if labels[v]==c) for c in sorted(set(labels.values()))]
    return labels,blocks


def coarse(g,blocks):
    group={v:i for i,b in enumerate(blocks) for v in b}
    h=nx.Graph()
    h.add_nodes_from((i,{'size':len(b)}) for i,b in enumerate(blocks))
    weights={}
    for u,v in g.edges:
        key=tuple(sorted((group[u],group[v])))
        weights[key]=weights.get(key,0)+1
    for (u,v),w in weights.items():h.add_edge(u,v,weight=w)
    return h,sum(w for (u,v),w in weights.items() if u==v)


def same(a,b):
    return nx.is_isomorphic(a,b,node_match=lambda x,y:x['size']==y['size'],
                            edge_match=lambda x,y:x['weight']==y['weight'])


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((CACHE/'manifest.json').read_text())
    with (CACHE/'raw_graphs.pickle').open('rb') as f:graphs=pickle.load(f)
    train=manifest['splits']['train']
    # Fixed quantile positions in training edge-count order; no test or quality information.
    order=sorted(train,key=lambda i:(graphs[i].number_of_edges(),i))
    indices=[order[int(round(q*(len(order)-1)))] for q in np.linspace(0,1,12)]
    result={'cache':str(CACHE),'selection':'12 equally spaced order-statistic ranks of training edge count',
            'selection_indices':indices,'alt_seed_base_offsets':ALTS,'base_seed_rule':'2718 + TU source index',
            'graphs':[]}
    for i in indices:
        g=graphs[i];source_id=manifest['source_ids'][i]
        variants=[];hs=[];labels=[]
        for seed in (BASE+source_id,*(offset+source_id for offset in ALTS)):
            lab,blocks=partition(g,seed)
            h,within=coarse(g,blocks)
            variants.append({'seed':seed,'community_sizes':sorted(map(len,blocks)),
                'community_count':len(blocks),'modularity':float(nx.community.modularity(g,blocks)),
                'within_edges':within,'between_edges':g.number_of_edges()-within,
                'coarse_edges':h.number_of_edges(),'coarse_selfloops':nx.number_of_selfloops(h)})
            hs.append(h);labels.append([lab[v] for v in sorted(g)])
        pairs=[]
        for a,b in ((0,1),(0,2),(1,2)):
            pairs.append({'seeds':[variants[a]['seed'],variants[b]['seed']],
                          'ari':float(adjusted_rand_score(labels[a],labels[b])),
                          'weighted_coarse_isomorphic':same(hs[a],hs[b])})
        result['graphs'].append({'selection_index':i,'source_id':source_id,'nodes':len(g),
                                'edges':g.number_of_edges(),'variants':variants,'pairs':pairs})
        print(i,source_id,len(g),g.number_of_edges(),
              [round(p['ari'],3) for p in pairs],[p['weighted_coarse_isomorphic'] for p in pairs],flush=True)
        (OUT/'phase1.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
