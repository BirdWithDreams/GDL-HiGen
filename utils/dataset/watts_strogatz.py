"""Unconditioned, seeded Watts–Strogatz datasets and configuration-specific HG caches."""
import hashlib
import json
from pathlib import Path
import pickle
import time

import networkx as nx
import numpy as np
import sklearn
import torch


def graph_properties(graph):
    degrees = np.array([degree for _, degree in graph.degree()])
    return {
        'nodes': len(graph), 'edges': graph.number_of_edges(),
        'connected': nx.is_connected(graph),
        'components': nx.number_connected_components(graph),
        'degree_min': int(degrees.min()), 'degree_max': int(degrees.max()),
        'degree_mean': float(degrees.mean()), 'degree_std': float(degrees.std()),
        'degree_histogram': nx.degree_histogram(graph),
        'average_clustering': float(nx.average_clustering(graph)),
    }


def generate_watts_strogatz(spec):
    """One call per seed; never retry, filter, or take a largest component."""
    n, k, count = (int(spec[key]) for key in ('n', 'k', 'num_graphs'))
    p, seed = float(spec['p']), int(spec['seed'])
    if not (n > k >= 2 and k % 2 == 0 and count > 0 and 0 <= p <= 1):
        raise ValueError('Require n > even k >= 2, num_graphs > 0, and p in [0,1]')
    graphs = []
    for index in range(count):
        graph = nx.watts_strogatz_graph(n, k, p, seed=seed + index)
        graph.graph.update(sample_id=index, seed=seed + index, p=p)
        graphs.append(graph)
    return graphs


def split_indices(count, train_ratio, dev_ratio, seed, shuffle=True):
    if not (0 < train_ratio <= 1 and 0 <= dev_ratio < 1 and train_ratio + dev_ratio <= 1):
        raise ValueError('Invalid disjoint split ratios')
    indices = np.random.RandomState(seed).permutation(count) if shuffle else np.arange(count)
    n_train, n_dev = int(count * train_ratio), int(count * dev_ratio)
    if n_train == 0:
        raise ValueError('Training split is empty')
    return {key: [int(index) for index in part] for key, part in zip(
        ('train', 'dev', 'test'),
        (indices[:n_train], indices[n_train:n_train + n_dev], indices[n_train + n_dev:]))}


def prepare_cache(config):
    dataset = config.dataset
    if dataset.get('generator') != 'watts_strogatz':
        return
    # Hash preprocessing sources as well as parameters and dependency versions:
    # changing code, seeds, ordering, levels, or splits cannot reuse an old HG.
    source_dir = Path(__file__).parent
    sources = [Path(__file__), source_dir / 'dataset_preprocessing.py',
               source_dir / 'graph_corsening.py', source_dir / 'graph_reorder.py',
               source_dir / 'make_hierarchical_graph.py', source_dir.parent / 'graph_helper.py']
    identity = {
        'schema': 1, 'name': dataset.name, 'ws': dict(dataset.ws),
        'coarsening_alg': dataset.coarsening_alg, 'num_levels': dataset.num_levels,
        'coarsening_seed': dataset.coarsening_seed, 'node_order': dataset.node_order,
        'level_startFromRoot': dataset.level_startFromRoot,
        'train_ratio': dataset.train_ratio, 'dev_ratio': dataset.dev_ratio,
        'split_seed': dataset.split_seed, 'split_shuffle': dataset.get('split_shuffle', True),
        'versions': {'networkx': nx.__version__, 'sklearn': sklearn.__version__,
                     'numpy': np.__version__, 'torch': torch.__version__},
        'source_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    dataset.cache_root = dataset.get('cache_root', dataset.data_path)
    dataset.cache_id = digest
    dataset.data_path = str(Path(dataset.cache_root) / dataset.name / digest)
    dataset.cache_identity = identity


def load_watts_strogatz(dataset, num_levels, limit=None, raw_only=False):
    from utils.dataset.dataset_preprocessing import get_HG_of_orders

    if num_levels != 2 or dataset.coarsening_alg != 'SC0':
        raise ValueError('Watts–Strogatz integration requires SC0 and exactly two levels')
    started = time.perf_counter()
    graphs = generate_watts_strogatz(dataset.ws)
    root = Path(dataset.data_path)
    root.mkdir(parents=True, exist_ok=True)
    properties = [dict(sample_id=i, seed=g.graph['seed'], **graph_properties(g))
                  for i, g in enumerate(graphs)]
    manifest = {'identity': dataset.cache_identity, 'cache_id': dataset.cache_id,
                'graphs': properties,
                'splits': split_indices(len(graphs), dataset.train_ratio, dataset.dev_ratio,
                                        dataset.split_seed, dataset.get('split_shuffle', True))}
    manifest_path = root / 'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError(f'Cache manifest mismatch: {manifest_path}')
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    with (root / 'raw_graphs.pickle').open('wb') as stream:
        pickle.dump(graphs, stream)
    if raw_only:
        return graphs
    orders = dataset.node_order if isinstance(dataset.node_order, list) else [dataset.node_order]
    selected = list(enumerate(graphs)) if limit is None else list(enumerate(graphs))[:limit]
    output, timings = [], []
    for index, graph in selected:
        # Existing ordering/coarsening assumes connected graphs. Fail visibly;
        # preserve every raw sample and its properties rather than condition WS.
        if not nx.is_connected(graph):
            raise ValueError(f'WS sample {index} is disconnected; retained raw, no HG created. '
                             'Disconnected support must be designed explicitly; no resampling is allowed.')
        graph_orders = []
        for order in orders:
            path = root / f'hierarchy_{index:04d}_{order}.pickle'
            tick = time.perf_counter()
            rebuild = dataset.is_overwrite_precompute or not path.exists()
            if rebuild:
                hg = get_HG_of_orders(
                    graph, node_orders=[order], num_levels=num_levels,
                    to_remove_minor_CG=False, level_startFromRoot=dataset.level_startFromRoot,
                    coarsening_alg='SC0', coarsening_seed=dataset.coarsening_seed + index,
                    graph_name=dataset.name, g_id=f'{dataset.name}_{index:04d}')
                hg = hg[0]
                leaf = hg.to_networkx(level='leaf')
                if len(leaf) != len(graph) or leaf.number_of_edges() != graph.number_of_edges():
                    raise ValueError(f'Preprocessing changed WS sample {index}')
                with path.open('wb') as stream:
                    pickle.dump(hg, stream)
            else:
                with path.open('rb') as stream:
                    hg = pickle.load(stream)
            graph_orders.append(hg)
            timings.append({'sample_id': index, 'order': order, 'rebuilt': rebuild,
                            'seconds': time.perf_counter() - tick})
        output.append(graph_orders)
    (root / 'last_preprocessing.json').write_text(json.dumps({
        'seconds': time.perf_counter() - started, 'graphs': timings}, indent=2) + '\n')
    return output
