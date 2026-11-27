"""Shared checks for graph-generation evaluations."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
import utils.eval_helper as metrics


def topology_key(graph):
    """An isomorphism-invariant prefilter, never an isomorphism decision."""
    if graph.is_directed() or graph.is_multigraph():
        raise ValueError('Topology policy requires undirected simple graphs')
    return (graph.number_of_nodes(), graph.number_of_edges(),
            nx.weisfeiler_lehman_graph_hash(graph))


def group_topologies(graphs_by_id):
    """Partition IDs by exact, attribute-agnostic NetworkX isomorphism."""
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


def audit_cross_split_topology(splits):
    """Check every cross-split candidate with an exact isomorphism test."""
    buckets = {}
    for split in ('train', 'dev', 'test'):
        for graph_id, graph in splits[split]:
            buckets.setdefault(topology_key(graph), []).append((split, graph_id, graph))
    matches = []
    checked = 0
    for entries in buckets.values():
        for i, (split_a, id_a, graph_a) in enumerate(entries):
            for split_b, id_b, graph_b in entries[i + 1:]:
                if split_a == split_b:
                    continue
                checked += 1
                if nx.is_isomorphic(graph_a, graph_b):
                    matches.append({'split_a': split_a, 'id_a': id_a,
                                    'split_b': split_b, 'id_b': id_b})
    return {'method': 'node count, edge count and WL hash prefilter; exact networkx.is_isomorphic on every cross-split candidate',
            'attributes': 'ignored', 'candidate_pairs_checked': checked,
            'match_count': len(matches), 'matches': matches}


def audit_splits(splits, manifest_path):
    manifest_data = json.loads(Path(manifest_path).read_text())
    manifest = manifest_data['splits']
    if manifest_data.get('split_policy') not in (None, 'topology_grouped_v1'):
        raise ValueError(f"Unsupported split policy: {manifest_data['split_policy']}")
    ids = {}
    for split, graphs in splits.items():
        ids[split] = [str(g[0][-1].id) for g in graphs]
        counts = Counter(ids[split])
        duplicates = sorted(k for k, n in counts.items() if n > 1)
        if duplicates:
            raise ValueError(f'{split}: duplicate graph IDs: {duplicates}')
        if set(ids[split]) != set(manifest[split]) or len(ids[split]) != len(manifest[split]):
            raise ValueError(f'{split}: loaded IDs differ from split manifest')
    for a, b in [('train', 'dev'), ('train', 'test'), ('dev', 'test')]:
        overlap = sorted(set(ids[a]) & set(ids[b]))
        if overlap:
            raise ValueError(f'{a}/{b} overlap: {overlap}')
    fingerprints = {}
    for split, graphs in splits.items():
        records = []
        for graph_id, graph in zip(ids[split], graphs):
            leaf = graph[0].to_networkx(level='leaf', add_node_parts=True, add_child_cluster=True)
            records.append((graph_id, leaf.number_of_nodes(), leaf.number_of_edges(),
                            nx.weisfeiler_lehman_graph_hash(leaf)))
        fingerprints[split] = hashlib.sha256(json.dumps(sorted(records)).encode()).hexdigest()
    result = {'counts': {k: len(v) for k, v in ids.items()},
            'leaf_structure_fingerprints': fingerprints,
            'manifest_sha256': hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
            'overlap': 'none by graph ID',
            'limitation': 'ID disjointness does not exclude duplicate content; WL hashes do not prove graph isomorphism or preserve attributes.'}
    if manifest_data.get('split_policy') == 'topology_grouped_v1':
        topology_splits = {split: [(graph_id, graph[0].to_networkx(level='leaf', add_node_parts=True,
                                                                  add_child_cluster=True))
                                   for graph_id, graph in zip(ids[split], graphs)]
                           for split, graphs in splits.items()}
        topology = audit_cross_split_topology(topology_splits)
        if topology['match_count']:
            raise ValueError(f"Cross-split isomorphic topologies: {topology['matches']}")
        result['topology_audit'] = topology
        result['limitation'] = 'Exact topology check ignores attributes; it does not prove attribute identity or checkpoint provenance.'
    return result


def evaluation_settings(config):
    def digest(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return {
        'requested_graphs': int(config['test']['num_test_gen']),
        'generation_batch_size': int(config['test']['batch_size']),
        'generation_completion': config['model']['gen_completion'],
        'is_connected_graph': bool(config['model']['is_connected_graph']),
        'is_test_ER': bool(config['test']['is_test_ER']),
        'hierarchy_levels': int(config['dataset']['num_levels']),
        'kernel': 'gaussian_tv',
        'metrics': {'degree': {'sigma': 1.0}, 'clustering': {'sigma': 0.1, 'bins': 100},
                    'orbit': {'sigma': 30.0, 'histogram_normalization': False},
                    'spectral': {'sigma': 1.0, 'bins': 200, 'range': [-0.00001, 2]}},
        'reference_preprocessing': 'leaf; add_node_parts=True; add_child_cluster=True',
        'generated_preprocessing': 'last level of saved all-level conversion; add_node_parts=False; add_child_cluster=True',
        'empty_generated': 'excluded', 'orbit_self_loops': 'removed from copies only for orbit',
        'source_sha256': {p: digest(p) for p in ['utils/eval_helper.py', 'utils/dist_helper.py',
                                                   'utils/graph_helper.py', 'higen_runner.py',
                                                   'utils/orca/orca', 'scripts/evaluation_audit.py']},
    }


def audit_generated(records, requested):
    graphs = []
    none_count = empty = 0
    for record in records:
        if record is None or len(record) == 0 or record[-1] is None:
            none_count += 1
            continue
        graph = record[-1]
        if graph.number_of_nodes() == 0:
            empty += 1
        else:
            graphs.append(graph)
    report = {'requested': requested, 'returned_records': len(records), 'none_or_missing_leaf': none_count,
              'empty': empty, 'valid_nonempty': len(graphs),
              'missing_records': max(requested - len(records), 0),
              'extra_records': max(len(records) - requested, 0),
              'limitation': 'Saved records cannot identify exceptions or individual attempts before serialization.'}
    return graphs, report


def score_graphs(refs, generated):
    if not refs or not generated or any(g is None or g.number_of_nodes() == 0 for g in refs):
        raise ValueError('Reference and generated sets must contain nonempty graphs')
    scores = {name: float(fn(refs, generated, kernel='gaussian_tv')) for name, fn in [
        ('degree', metrics.degree_stats), ('clustering', metrics.clustering_stats),
        ('spectral', metrics.spectral_stats)]}
    counts = {'attempted': 0, 'succeeded': 0, 'failed': 0, 'errors': []}
    original = metrics.orca
    def audited_orca(graph):
        counts['attempted'] += 1
        try:
            result = original(graph)
        except Exception as exc:
            counts['failed'] += 1
            counts['errors'].append({'index': counts['attempted'] - 1, 'error': repr(exc)})
            raise
        counts['succeeded'] += 1
        return result
    metrics.orca = audited_orca
    try:
        # orbit_stats_all mutates input graphs by removing self-loops.
        scores['orbit'] = float(metrics.orbit_stats_all([g.copy() for g in refs],
                                                         [g.copy() for g in generated], kernel='gaussian_tv'))
    finally:
        metrics.orca = original
    counts['reference_attempted'] = len(refs)
    counts['generated_attempted'] = len(generated)
    counts['reference_failed'] = sum(e['index'] < len(refs) for e in counts['errors'])
    counts['generated_failed'] = counts['failed'] - counts['reference_failed']
    return scores, counts
