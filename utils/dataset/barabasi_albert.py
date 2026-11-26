"""Seeded ordinary NetworkX BA cohorts, preserving every source graph."""
import hashlib
import json
from pathlib import Path
import pickle
import time

import networkx as nx
import numpy as np
import sklearn
import torch

from utils.dataset.watts_strogatz import graph_properties, split_indices


def generate_barabasi_albert(spec):
    n, m, count, seed = (spec[key] for key in ('n', 'm', 'num_graphs', 'seed'))
    if any(not isinstance(value, int) for value in (n, m, count, seed)):
        raise ValueError('BA n, m, count and seed must be integers')
    if not (1 <= m < n and count > 0):
        raise ValueError('Require 1 <= m < n and num_graphs > 0')
    graphs = []
    for index in range(count):
        # Keep NetworkX's default star(m+1) initialization, no retries/filters.
        graph = nx.barabasi_albert_graph(n=n, m=m, seed=seed + index)
        graph.graph.update(sample_id=index, seed=seed + index, generator='barabasi_albert')
        graphs.append(graph)
    return graphs


def prepare_ba_cache(config):
    dataset = config.dataset
    source = Path(__file__).parent
    paths = [Path(__file__), source / 'synthetic_cache.py', source / 'watts_strogatz.py',
             source / 'dataset_preprocessing.py', source / 'graph_corsening.py',
             source / 'graph_reorder.py', source / 'make_hierarchical_graph.py',
             source.parent / 'graph_helper.py']
    identity = {
        'schema': 1, 'generator': 'barabasi_albert', 'name': dataset.name,
        'ba': dict(dataset.ba), 'initial_graph': 'NetworkX default star(m+1)',
        'coarsening_alg': dataset.coarsening_alg, 'num_levels': dataset.num_levels,
        'coarsening_seed': dataset.coarsening_seed, 'node_order': dataset.node_order,
        'level_startFromRoot': dataset.level_startFromRoot,
        'train_ratio': dataset.train_ratio, 'dev_ratio': dataset.dev_ratio,
        'split_seed': dataset.split_seed, 'split_shuffle': dataset.get('split_shuffle', True),
        'versions': {'networkx': nx.__version__, 'sklearn': sklearn.__version__,
                     'numpy': np.__version__, 'torch': torch.__version__},
        'source_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    dataset.cache_root = dataset.get('cache_root', dataset.data_path)
    dataset.cache_id = digest
    dataset.cache_identity = identity
    dataset.data_path = str(Path(dataset.cache_root) / dataset.name / digest)


def load_barabasi_albert(dataset, num_levels, limit=None, raw_only=False):
    from utils.dataset.dataset_preprocessing import get_HG_of_orders

    if num_levels != 2 or dataset.coarsening_alg != 'SC0':
        raise ValueError('BA integration requires SC0 and exactly two levels')
    tick = time.perf_counter()
    graphs = generate_barabasi_albert(dataset.ba)
    root = Path(dataset.data_path)
    root.mkdir(parents=True, exist_ok=True)
    manifest = {'identity': dataset.cache_identity, 'cache_id': dataset.cache_id,
                'graphs': [dict(sample_id=i, seed=g.graph['seed'], **graph_properties(g))
                           for i, g in enumerate(graphs)],
                'splits': split_indices(len(graphs), dataset.train_ratio, dataset.dev_ratio,
                                        dataset.split_seed, dataset.get('split_shuffle', True))}
    path = root / 'manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError(f'BA cache manifest mismatch: {path}')
    path.write_text(json.dumps(manifest, indent=2)+'\n')
    with (root / 'raw_graphs.pickle').open('wb') as stream:
        pickle.dump(graphs, stream)
    if raw_only:
        return graphs
    orders = dataset.node_order if isinstance(dataset.node_order, list) else [dataset.node_order]
    output, timings = [], []
    selected = list(enumerate(graphs)) if limit is None else list(enumerate(graphs))[:limit]
    for index, graph in selected:
        if not nx.is_connected(graph):
            raise ValueError(f'BA sample {index} disconnected: retained raw; no resampling or component filtering')
        graph_orders = []
        for order in orders:
            path = root / f'hierarchy_{index:04d}_{order}.pickle'
            started = time.perf_counter()
            rebuild = dataset.is_overwrite_precompute or not path.exists()
            if rebuild:
                hg = get_HG_of_orders(graph, node_orders=[order], num_levels=2,
                                     to_remove_minor_CG=False, level_startFromRoot=dataset.level_startFromRoot,
                                     coarsening_alg='SC0', coarsening_seed=dataset.coarsening_seed+index,
                                     graph_name=dataset.name, g_id=f'{dataset.name}_{index:04d}')[0]
                leaf = hg.to_networkx(level='leaf')
                if len(leaf) != len(graph) or leaf.number_of_edges() != graph.number_of_edges():
                    raise ValueError(f'BA preprocessing changed sample {index}')
                with path.open('wb') as stream:
                    pickle.dump(hg, stream)
            else:
                with path.open('rb') as stream:
                    hg = pickle.load(stream)
            graph_orders.append(hg)
            timings.append({'sample_id': index, 'order': order, 'rebuilt': rebuild,
                            'seconds': time.perf_counter()-started})
        output.append(graph_orders)
    (root/'last_preprocessing.json').write_text(json.dumps({
        'seconds': time.perf_counter()-tick, 'graphs': timings}, indent=2)+'\n')
    return output
