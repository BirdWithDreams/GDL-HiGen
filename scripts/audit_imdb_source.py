"""Audit original TU/PyG topology, all-catalog isomorphism groups and selected split overlap."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time
import signal

import networkx as nx
import numpy as np

from utils.dataset.imdb_binary import source_graphs
from utils.dataset.watts_strogatz import graph_properties,split_indices
from utils.graph_diversity import graph_signature


if __name__=='__main__':
    tick=time.perf_counter();root=Path('reports/imdb-binary')
    graphs=source_graphs('data/imdb/tu');raw=Path('data/imdb/tu/IMDB-BINARY/raw')
    indicator=np.loadtxt(raw/'IMDB-BINARY_graph_indicator.txt',dtype=int)
    adjacency=np.loadtxt(raw/'IMDB-BINARY_A.txt',delimiter=',',dtype=int)
    originals=[nx.Graph() for _ in graphs];maps={}
    for source_id in range(1000):
        nodes=(np.flatnonzero(indicator==source_id+1)+1).tolist()
        maps.update({node:(source_id,i) for i,node in enumerate(nodes)})
        originals[source_id].add_nodes_from(range(len(nodes)))
    for a,b in adjacency:
        ga,na=maps[int(a)];gb,nb=maps[int(b)];assert ga==gb
        originals[ga].add_edge(na,nb)
    assert len(graphs)==1000
    assert all(set(a)==set(b) and set(a.edges())==set(b.edges()) for a,b in zip(graphs,originals))
    properties=[]
    for index,g in enumerate(graphs):
        lcc=g.subgraph(max(nx.connected_components(g),key=len))
        relabeled=nx.convert_node_labels_to_integers(g)
        assert set(g)==set(relabeled) and set(g.edges())==set(relabeled.edges())
        properties.append(dict(source_index=index,tu_graph_id=index+1,**graph_properties(g),density=nx.density(g),
                               lcc_nodes=len(lcc),lcc_edges=lcc.number_of_edges(),
                               lcc_nodes_removed=len(g)-len(lcc),lcc_edges_removed=g.number_of_edges()-lcc.number_of_edges()))
    buckets=defaultdict(list);groups=[];class_id=[];unresolved=[]
    def timeout_handler(signum,frame): raise TimeoutError('Bounded graph isomorphism check')
    signal.signal(signal.SIGALRM,timeout_handler)
    def isomorphic(a,b):
        signal.setitimer(signal.ITIMER_REAL,2.)
        try: return nx.vf2pp_is_isomorphic(a,b)
        finally: signal.setitimer(signal.ITIMER_REAL,0)
    for index,g in enumerate(graphs):
        key=(len(g),g.number_of_edges(),nx.weisfeiler_lehman_graph_hash(g,iterations=5))
        matched=None
        for representative,cid in buckets[key]:
            try:
                equal=isomorphic(g,graphs[representative])
            except TimeoutError:
                unresolved.append([index,representative]);equal=False
            if equal: matched=cid;break
        if matched is None:
            matched=len(groups);groups.append([]);buckets[key].append((index,matched))
        groups[matched].append(index);class_id.append(matched)
    ids=np.random.RandomState(341000).permutation(1000)[:120].tolist()
    splits=split_indices(120,.7,.1,2026)
    cross={}
    for a,b in [('train','dev'),('train','test'),('dev','test')]:
        ai=[ids[i] for i in splits[a]];bi=[ids[i] for i in splits[b]]
        shared=sorted(set(class_id[i] for i in ai)&set(class_id[i] for i in bi))
        cross[a+'_'+b]={'shared_isomorphism_classes':shared,
                       'source_pairs':[[i,j] for i in ai for j in bi if class_id[i]==class_id[j]]}
    def summary(indices):
        return {k:{'min':float(min(properties[i][k] for i in indices)),
                   'mean':float(np.mean([properties[i][k] for i in indices])),
                   'max':float(max(properties[i][k] for i in indices))} for k in ('nodes','edges','density','degree_mean','average_clustering')}
    audit={'provenance':{'dataset':'Original IMDB-BINARY','url':'https://www.chrsmrrs.com/graphkerneldatasets/IMDB-BINARY.zip',
                         'source_reference':'Yanardag and Vishwanathan, Deep Graph Kernels, KDD 2015; TU dataset source [14]',
                         'cleaned':False,'node_features_used':False,'classification_labels_used':False,
                         'license':'No dataset-specific license/README found in the TU raw download or dataset listing; no redistribution rights inferred',
                         'raw_files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in raw.glob('*') if p.is_file()}},
           'graph_count':1000,'pyg_matches_original_tu_topology':True,'full_summary':summary(range(1000)),
           'properties':properties,'disconnected_source_ids':[i for i,g in enumerate(graphs) if not nx.is_connected(g)],
           'self_loop_count':sum(nx.number_of_selfloops(g) for g in graphs),
           'lcc_removes_nodes':sum(p['lcc_nodes_removed'] for p in properties),
           'lcc_removes_edges':sum(p['lcc_edges_removed'] for p in properties),
           'isomorphism_class_count':len(groups),'isomorphism_groups':groups,'class_ids':class_id,
           'isomorphism_exact':not unresolved,'unresolved_isomorphism_pairs':unresolved,
           'wl_bucket_count_lower_bound':len(buckets),
           'literal_labeled_topology_count':len({graph_signature(g) for g in graphs}),
           'selection_seed':341000,'source_ids':ids,'selected_summary':summary(ids),
           'selected_isomorphism_classes':len({class_id[i] for i in ids}),
           'splits':splits,'cross_split_isomorphism':cross,'seconds':time.perf_counter()-tick}
    (root/'source-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps({k:audit[k] for k in ('graph_count','full_summary','selected_summary','isomorphism_class_count','selected_isomorphism_classes','cross_split_isomorphism','seconds')},indent=2))
