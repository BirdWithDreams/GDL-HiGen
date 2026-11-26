"""Validate trusted local smoke artifacts without changing generated graphs."""
import argparse
from collections import defaultdict
import json
import lzma
import math
from pathlib import Path
import pickle

import networkx as nx
import numpy as np


def validate(run_dir):
    with (run_dir / 'train_stats.p').open('rb') as stream:
        stats = pickle.load(stream)
    losses = [float(value) for value in stats['train_loss']]
    assert len(losses) == 2 and all(math.isfinite(value) for value in losses), losses
    with lzma.open(run_dir / 'gen_graphs_epoch_0000001.pickle.xz', 'rb') as stream:
        samples = pickle.load(stream)
    assert len(samples) == 3, len(samples)
    results = []
    for index, levels in enumerate(samples):
        assert len(levels) == 2
        coarse, leaf = levels
        for graph in levels:
            assert isinstance(graph, nx.Graph)
            assert not graph.is_directed() and not graph.is_multigraph()
            assert len(graph) > 0
            assert set(graph) == set(range(len(graph)))
            adjacency = nx.to_numpy_array(graph, weight='edge_weight')
            assert np.isfinite(adjacency).all()
            assert np.array_equal(adjacency, adjacency.T)
            for _, _, attributes in graph.edges(data=True):
                weight = float(attributes['edge_weight'])
                assert math.isfinite(weight) and weight > 0 and weight.is_integer()
        assert nx.number_of_selfloops(leaf) == 0
        assert nx.is_connected(leaf)
        # Check the hierarchy against actual weighted leaf edges, including
        # zero-budget singleton communities absent from the coarse diagonal.
        children = nx.get_node_attributes(coarse, 'child_nodes')
        assert set(children) == set(coarse)
        flattened = [int(node) for group in children.values() for node in group]
        assert sorted(flattened) == list(range(len(leaf)))
        parent = {int(node): int(group) for group, nodes in children.items() for node in nodes}
        assert all(int(leaf.nodes[node]['part_id_of_node']) == parent[node] for node in leaf)
        aggregated = defaultdict(float)
        for u, v, attributes in leaf.edges(data=True):
            key = tuple(sorted((parent[u], parent[v])))
            aggregated[key] += float(attributes['edge_weight'])
        expected = {tuple(sorted((u, v))): float(data['edge_weight'])
                    for u, v, data in coarse.edges(data=True)}
        assert dict(aggregated) == expected, (aggregated, expected)
        results.append({
            'sample': index,
            'coarse_nodes': len(coarse),
            'coarse_edges_including_loops': coarse.number_of_edges(),
            'leaf_nodes': len(leaf),
            'leaf_edges': leaf.number_of_edges(),
            'leaf_weight_sum': sum(float(d['edge_weight']) for _, _, d in leaf.edges(data=True)),
            'leaf_max_weight': max(float(d['edge_weight']) for _, _, d in leaf.edges(data=True)),
            'leaf_self_loops': 0,
            'connected': True,
            'hierarchy_weights_match': True,
        })
    return {'losses': losses, 'mean_step_loss': float(np.mean(losses)), 'graphs': results}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    print(json.dumps(validate(args.run_dir), indent=2))
