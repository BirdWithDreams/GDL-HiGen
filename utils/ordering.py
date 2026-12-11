"""Deterministic benchmark split preparation and fixed-hierarchy node orderings.

Used by RQ1/RQ3/RQ4 configs to build clean disjoint or topology-grouped splits
and fixed-hierarchy node permutations directly from tracked data archives.
"""
import glob
import json
import os
from pathlib import Path
import pickle
import random
import shutil
import zipfile

import networkx as nx
import numpy as np

from utils.community_block import permute_community_blocks
from utils.within_community import permute_within_communities


def ensure_extracted_benchmark(dataset_name, data_root='data'):
    """Extract tracked `data/<dataset>.zip` if its directory is missing."""
    data_root = Path(data_root)
    target = data_root / dataset_name
    archive = data_root / f'{dataset_name}.zip'
    if target.is_dir() and any(target.iterdir()):
        return target
    if not archive.is_file():
        return target
    with zipfile.ZipFile(archive, 'r') as zf:
        zf.extractall(data_root)
    return target


def topology_key(graph):
    return (
        graph.number_of_nodes(),
        graph.number_of_edges(),
        nx.weisfeiler_lehman_graph_hash(graph),
    )


def group_topologies(graphs_by_id):
    """Partition graph IDs by exact, attribute-agnostic NetworkX isomorphism."""
    buckets = {}
    for graph_id in sorted(graphs_by_id):
        graph = graphs_by_id[graph_id]
        bucket = buckets.setdefault(topology_key(graph), [])
        for group in bucket:
            if nx.is_isomorphic(graph, graphs_by_id[group[0]]):
                group.append(graph_id)
                break
        else:
            bucket.append([graph_id])
    return sorted((group for bucket in buckets.values() for group in bucket), key=lambda g: g[0])


def grouped_split(graphs_by_id, seed=1234, train_ratio=0.8, dev_fraction_of_train=0.2):
    """Shuffle exact topology groups and allocate to greatest fractional deficit."""
    groups = group_topologies(graphs_by_id)
    n = len(graphs_by_id)
    train_pool = int(n * train_ratio)
    dev = int(train_pool * dev_fraction_of_train)
    targets = {'train': train_pool - dev, 'dev': dev, 'test': n - train_pool}
    if len(groups) < 3 or min(targets.values()) == 0:
        raise ValueError('Need at least three topology groups and positive split targets')
    shuffled = [list(g) for g in groups]
    random.Random(seed).shuffle(shuffled)
    splits = {name: [] for name in ('train', 'dev', 'test')}
    for group in shuffled:
        name = max(splits, key=lambda s: (targets[s] - len(splits[s])) / targets[s])
        splits[name].extend(group)
    if any(not members for members in splits.values()):
        raise ValueError('Grouped allocation produced an empty split; choose another seed')
    return splits


def permute_all_levels(hg, seed):
    """Permute nodes inside communities and the order of community blocks."""
    hg_within, _ = permute_within_communities(hg, seed)
    hg_all, _, _ = permute_community_blocks(hg_within, seed)
    return hg_all


def ensure_topology_grouped_enzyme_split(output_root, seed=1234, source_root='data/enzyme',
                                         node_order='BFSDC', model_name='model_higen'):
    """Build or reuse the isomorphism-grouped ENZYMES split (RQ4)."""
    out_dir = Path(output_root) / 'enzyme'
    split_dirs = {
        split: out_dir / f'{model_name}_{split}_{node_order}_precompute'
        for split in ('train', 'dev', 'test')
    }
    if all(d.is_dir() and any(d.glob('*.p')) for d in split_dirs.values()):
        return out_dir

    source = ensure_extracted_benchmark('enzyme', Path(source_root).parent)
    files = sorted(
        glob.glob(os.path.join(source, f'{model_name}_train_{node_order}_precompute', '*.p'))
        + glob.glob(os.path.join(source, f'{model_name}_test_{node_order}_precompute', '*.p'))
    )
    if not files:
        raise FileNotFoundError(f'No precomputed ENZYMES train/test files found under {source}')

    by_id, graphs = {}, {}
    for file_path in files:
        with open(file_path, 'rb') as f:
            item = pickle.load(f)
        gid = str(item[0][-1].id)
        if gid in by_id:
            continue
        by_id[gid] = file_path
        graphs[gid] = item[0].to_networkx(level='leaf', add_node_parts=True, add_child_cluster=True)

    splits = grouped_split(graphs, seed=seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, members in splits.items():
        dest = split_dirs[split]
        dest.mkdir(parents=True, exist_ok=True)
        for i, gid in enumerate(members):
            shutil.copyfile(by_id[gid], dest / f'HG_{i:04d}.p')
    (out_dir / 'split_manifest.json').write_text(
        json.dumps({'seed': seed, 'mode': 'topology_grouped', 'splits': splits}, indent=2) + '\n'
    )
    return out_dir


def ensure_disjoint_split_from_archive(output_root, dataset_name, seed=1234,
                                       train_ratio=0.8, dev_ratio=0.16,
                                       node_order='BFSDC', model_name='model_higen',
                                       source_root='data'):
    """Build or reuse a disjoint train/dev/test split from a tracked benchmark archive."""
    out_dir = Path(output_root) / dataset_name
    split_dirs = {
        split: out_dir / f'{model_name}_{split}_{node_order}_precompute'
        for split in ('train', 'dev', 'test')
    }
    if all(d.is_dir() and any(d.glob('*.p')) for d in split_dirs.values()):
        return out_dir

    source = ensure_extracted_benchmark(dataset_name, source_root)
    files = sorted(
        glob.glob(os.path.join(source, f'{model_name}_train_{node_order}_precompute', '*.p'))
        + glob.glob(os.path.join(source, f'{model_name}_test_{node_order}_precompute', '*.p'))
    )
    if not files:
        raise FileNotFoundError(f'No precomputed train/test files found for {dataset_name} under {source}')

    by_id = {}
    for file_path in files:
        with open(file_path, 'rb') as f:
            item = pickle.load(f)
        gid = str(item[0][-1].id)
        if gid not in by_id:
            by_id[gid] = file_path

    ids = sorted(by_id)
    rng = np.random.RandomState(int(seed))
    rng.shuffle(ids)
    n = len(ids)
    train_pool = int(float(n) * train_ratio)
    n_dev = int(float(n) * dev_ratio)
    if n_dev >= train_pool:
        raise ValueError('Validation size must be smaller than the training pool')
    splits = {
        'dev': ids[:n_dev],
        'train': ids[n_dev:train_pool],
        'test': ids[train_pool:],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, members in splits.items():
        dest = split_dirs[split]
        dest.mkdir(parents=True, exist_ok=True)
        for i, gid in enumerate(members):
            shutil.copyfile(by_id[gid], dest / f'HG_{i:04d}.p')
    (out_dir / 'split_manifest.json').write_text(
        json.dumps({'seed': int(seed), 'mode': 'holdout_val_archive', 'splits': splits}, indent=2) + '\n'
    )
    return out_dir


def ensure_ordered_cache(base_data_path, dataset_name, ordering_mode, ordering_seed,
                         node_order='BFSDC', model_name='model_higen'):
    """Apply a deterministic fixed-hierarchy permutation to a precomputed cache.

    Returns the resolved data_path directory containing `<dataset_name>/...`.
    """
    if not ordering_mode or ordering_mode in ('none', 'canonical', 'bfsdc'):
        return base_data_path

    perm_fn = {
        'within_community': lambda hg, s: permute_within_communities(hg, s)[0],
        'community_block': lambda hg, s: permute_community_blocks(hg, s)[0],
        'all_level': permute_all_levels,
    }.get(ordering_mode)
    if perm_fn is None:
        raise ValueError(f'Unsupported dataset.ordering_mode: {ordering_mode}')

    src_root = Path(base_data_path) / dataset_name
    dst_parent = Path(base_data_path) / f'{ordering_mode}_seed{int(ordering_seed)}'
    dst_root = dst_parent / dataset_name
    split_dirs = {
        split: dst_root / f'{model_name}_{split}_{node_order}_precompute'
        for split in ('train', 'dev', 'test')
    }
    if all(d.is_dir() and any(d.glob('*.p')) for d in split_dirs.values()):
        return str(dst_parent)

    dst_root.mkdir(parents=True, exist_ok=True)
    for split, dst_dir in split_dirs.items():
        src_dir = src_root / f'{model_name}_{split}_{node_order}_precompute'
        if not src_dir.is_dir():
            raise FileNotFoundError(f'Missing source split cache: {src_dir}')
        dst_dir.mkdir(parents=True, exist_ok=True)
        for src_file in sorted(src_dir.glob('*.p')):
            with open(src_file, 'rb') as f:
                hg_list = pickle.load(f)
            permuted = [perm_fn(hg, int(ordering_seed)) for hg in hg_list]
            with open(dst_dir / src_file.name, 'wb') as f:
                pickle.dump(permuted, f)
    (dst_root / 'ordering_manifest.json').write_text(
        json.dumps({'ordering_mode': ordering_mode, 'ordering_seed': int(ordering_seed)}, indent=2) + '\n'
    )
    return str(dst_parent)


def extract_ordered_adjacencies(data_path, dataset_name, node_order='BFSDC', model_name='model_higen'):
    """Read leaf adjacency matrices in exact cached node order (for matched GRAN runs)."""
    root = Path(data_path) / dataset_name
    result = {}
    for split in ('train', 'dev', 'test'):
        folder = root / f'{model_name}_{split}_{node_order}_precompute'
        adjs, graphs = [], []
        for path in sorted(folder.glob('*.p')):
            with open(path, 'rb') as f:
                hg = pickle.load(f)[0]
            leaf = hg[-1]
            adj = leaf.adj(is_weighted=False).detach().cpu().numpy().astype(np.float32)
            np.fill_diagonal(adj, 0.0)
            adjs.append(adj)
            graphs.append(nx.from_numpy_array(adj))
        result[split] = {'adjs': adjs, 'graphs': graphs}
    return result
