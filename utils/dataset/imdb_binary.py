"""Original TU IMDB-BINARY, structure-only selection and source-identity caches."""
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import time

import networkx as nx
import numpy as np
import sklearn
import torch
import torch_geometric
from torch_geometric.datasets import TUDataset

from utils.dataset.watts_strogatz import graph_properties, split_indices


def source_graphs(root):
    dataset=TUDataset(root=root,name='IMDB-BINARY',cleaned=False,use_node_attr=False,use_edge_attr=False,
                      transform=None,pre_transform=None,pre_filter=None)
    graphs=[]
    for index in range(len(dataset)):
        data=dataset[index]
        graph=nx.Graph()
        graph.add_nodes_from(range(data.num_nodes))
        graph.add_edges_from(data.edge_index.t().tolist())
        # Never read/copy y or x: only edges, node count and source identity.
        graph.graph.update(source_index=index,tu_graph_id=index+1)
        graphs.append(graph)
    return graphs


def selected_graphs(spec):
    graphs=source_graphs(spec['root'])
    count=int(spec['num_graphs'])
    if not 1<=count<=len(graphs): raise ValueError('Invalid IMDB selection count')
    ids=spec.get('source_ids')
    if ids is None:
        ids=np.random.RandomState(int(spec['selection_seed'])).permutation(len(graphs))[:count].tolist()
    else:
        ids=list(map(int,ids))
        if len(ids)!=count or len(set(ids))!=count or any(i<0 or i>=len(graphs) for i in ids):
            raise ValueError('Invalid explicit source IDs (integration-only convention)')
    return [graphs[index] for index in ids],ids


def prepare_imdb_cache(config):
    d=config.dataset
    graphs,ids=selected_graphs(d.imdb)
    source=Path(__file__).parent
    raw=Path(d.imdb.root)/'IMDB-BINARY/raw'
    paths=[Path(__file__),source/'synthetic_cache.py',source/'dataset_preprocessing.py',source/'watts_strogatz.py',
           source/'graph_corsening.py',source/'graph_reorder.py',source/'make_hierarchical_graph.py',source.parent/'graph_helper.py']
    hybrid=d.imdb.get('hybrid')
    if hybrid:
        for label in ('base_cache','alt_cache'):
            source_manifest=Path(hybrid[label])/'manifest.json'
            if not source_manifest.is_file(): raise ValueError(f'Missing hybrid source manifest: {source_manifest}')
        old_manifests=[json.loads((Path(hybrid[k])/'manifest.json').read_text()) for k in ('base_cache','alt_cache')]
        if old_manifests[0]['source_ids']!=ids or old_manifests[1]['source_ids']!=ids:
            raise ValueError('Hybrid sources have different source identities')
        if old_manifests[0]['splits']!=old_manifests[1]['splits']:
            raise ValueError('Hybrid sources have different splits')
    identity={'schema':1,'generator':'imdb_binary','name':d.name,'imdb':dict(d.imdb),'source_ids':ids,
              'raw_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(raw.glob('*')) if p.is_file()},
              'hybrid_source_manifest_sha256':({k:hashlib.sha256((Path(hybrid[k])/'manifest.json').read_bytes()).hexdigest()
                  for k in ('base_cache','alt_cache')} if hybrid else None),
              'coarsening_alg':d.coarsening_alg,'num_levels':d.num_levels,'coarsening_seed':d.coarsening_seed,
              'node_order':d.node_order,'level_startFromRoot':d.level_startFromRoot,'train_ratio':d.train_ratio,
              'dev_ratio':d.dev_ratio,'split_seed':d.split_seed,'split_shuffle':d.get('split_shuffle',True),
              'component_policy':'preserve all; explicit failure if disconnected; no filtering',
              'capacity_rule':'training maximum source nodes',
              'versions':{'networkx':nx.__version__,'sklearn':sklearn.__version__,'numpy':np.__version__,
                          'torch':torch.__version__,'pyg':torch_geometric.__version__},
              'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    digest=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    d.cache_root=d.get('cache_root',d.data_path);d.cache_id=digest;d.cache_identity=identity
    d.data_path=str(Path(d.cache_root)/d.name/digest)
    split=split_indices(len(graphs),d.train_ratio,d.dev_ratio,d.split_seed,d.get('split_shuffle',True))
    d.max_num_nodes_all=max(len(graphs[i]) for i in split['train'])


def load_imdb_binary(d,num_levels,limit=None):
    from utils.dataset.dataset_preprocessing import get_HG_of_orders
    if num_levels!=2 or d.coarsening_alg!='SC0': raise ValueError('IMDB requires two-level SC0')
    tick=time.perf_counter();graphs,ids=selected_graphs(d.imdb)
    root=Path(d.data_path);root.mkdir(parents=True,exist_ok=True)
    manifest={'identity':d.cache_identity,'cache_id':d.cache_id,'source_ids':ids,
              'graphs':[dict(selection_index=i,source_index=ids[i],tu_graph_id=ids[i]+1,
                             **graph_properties(g),density=nx.density(g)) for i,g in enumerate(graphs)],
              'splits':split_indices(len(graphs),d.train_ratio,d.dev_ratio,d.split_seed,d.get('split_shuffle',True)),
              'resolved_max_num_nodes_all':d.max_num_nodes_all}
    path=root/'manifest.json'
    if path.exists() and json.loads(path.read_text())!=manifest: raise ValueError('IMDB cache manifest mismatch')
    path.write_text(json.dumps(manifest,indent=2)+'\n')
    with (root/'raw_graphs.pickle').open('wb') as f: pickle.dump(graphs,f)
    output=[];timings=[]
    pairs=list(enumerate(graphs)) if limit is None else list(enumerate(graphs))[:limit]
    hybrid=d.imdb.get('hybrid')
    if hybrid:
        swap=set(map(int,hybrid['swap_source_ids']))
        train=set(manifest['splits']['train'])
        selected={index for index in train if ids[index] in swap}
        if len(selected)!=len(swap) or any(ids[index] in swap for index in set(range(len(graphs)))-train):
            raise ValueError('Hybrid swap IDs must identify training sources only')
    orders=d.node_order if isinstance(d.node_order,list) else [d.node_order]
    for index,graph in pairs:
        if not nx.is_connected(graph): raise ValueError(f'IMDB source {ids[index]} disconnected; retained raw without alteration')
        graph_orders=[]
        for order in orders:
            path=root/f'hierarchy_{index:04d}_{order}.pickle';start=time.perf_counter()
            rebuild=d.is_overwrite_precompute or not path.exists()
            if rebuild and hybrid:
                origin=Path(hybrid['alt_cache'] if index in selected else hybrid['base_cache'])/path.name
                if not origin.is_file(): raise ValueError(f'Missing hybrid hierarchy: {origin}')
                shutil.copyfile(origin,path)
                with path.open('rb') as f: hg=pickle.load(f)
                leaf=hg.to_networkx(level='leaf')
                if len(leaf)!=len(graph) or leaf.number_of_edges()!=graph.number_of_edges() or not nx.vf2pp_is_isomorphic(leaf,graph):
                    raise ValueError(f'Hybrid hierarchy does not preserve IMDB source {ids[index]}')
            elif rebuild:
                hg=get_HG_of_orders(graph,node_orders=[order],num_levels=2,to_remove_minor_CG=False,
                                    level_startFromRoot=d.level_startFromRoot,coarsening_alg='SC0',
                                    coarsening_seed=d.coarsening_seed+ids[index],graph_name=d.name,
                                    g_id=f'{d.name}_source{ids[index]:04d}')[0]
                leaf=hg.to_networkx(level='leaf')
                if len(leaf)!=len(graph) or leaf.number_of_edges()!=graph.number_of_edges():
                    raise ValueError(f'IMDB preprocessing altered source {ids[index]}')
                with path.open('wb') as f: pickle.dump(hg,f)
            else:
                with path.open('rb') as f: hg=pickle.load(f)
                if hybrid:
                    origin=Path(hybrid['alt_cache'] if index in selected else hybrid['base_cache'])/path.name
                    if hashlib.sha256(origin.read_bytes()).digest()!=hashlib.sha256(path.read_bytes()).digest():
                        raise ValueError(f'Hybrid hierarchy cache mismatch: {path}')
            graph_orders.append(hg)
            timings.append({'selection_index':index,'source_index':ids[index],'rebuilt':rebuild,'seconds':time.perf_counter()-start})
        output.append(graph_orders)
    (root/'last_preprocessing.json').write_text(json.dumps({'seconds':time.perf_counter()-tick,'graphs':timings},indent=2)+'\n')
    return output
