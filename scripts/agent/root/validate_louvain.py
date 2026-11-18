"""Compare Louvain structure and partitions with trusted author caches."""
import contextlib
import io
import pickle
from pathlib import Path

import networkx as nx
import numpy as np
from sklearn.metrics import adjusted_rand_score

from utils.dataset.graph_corsening import get_coarsened_graphs
from utils.dataset.make_hierarchical_graph import graph_to_hierarchical_graph


def verify_hg(hg):
    leaf = hg.to_networkx(level='leaf')
    parent = hg.to_networkx(level=0)
    labels = hg[1].part_id_of_node
    expected = {}
    for u, v, data in leaf.edges(data=True):
        key = tuple(sorted((int(labels[u]), int(labels[v]))))
        expected[key] = expected.get(key, 0) + data['edge_weight']
    actual = {tuple(sorted((u, v))): data['edge_weight'] for u, v, data in parent.edges(data=True)}
    assert expected == actual, (expected, actual)
    assert sum(expected.values()) == sum(d['edge_weight'] for _, _, d in leaf.edges(data=True))
    assert set(labels) == set(parent.nodes)
    return leaf, labels


def main():
    synthetic = nx.connected_caveman_graph(3, 5)
    first = get_coarsened_graphs(synthetic, 2, coarsening_alg='Louvain', louvain_seed=1234)
    second = get_coarsened_graphs(synthetic, 2, coarsening_alg='Louvain', louvain_seed=1234)
    assert nx.get_node_attributes(first[0], 'parent_cluster') == nx.get_node_attributes(second[0], 'parent_cluster')
    assert first[1].size(weight='weight') == synthetic.size(weight='weight')
    weighted = nx.Graph()
    weighted.add_weighted_edges_from([(0, 1, 4), (1, 2, 2), (2, 3, 3), (0, 3, 1)])
    low, high = get_coarsened_graphs(weighted, 2, coarsening_alg='Louvain', louvain_seed=1234)
    assert high.size(weight='weight') == weighted.size(weight='weight')
    groups = nx.get_node_attributes(low, 'parent_cluster')
    for a, b, data in high.edges(data=True):
        expected = sum(d['weight'] for u, v, d in low.edges(data=True)
                       if {groups[u], groups[v]} == {a, b})
        assert data['weight'] == expected

    for name, order, total in [('enzyme', 'BFSDC', 562), ('SBM', 'DFS', 200)]:
        results = []
        for i in np.linspace(0, total - 1, 20, dtype=int):
            path = Path('data') / name / f'{name}_{i}_{order}_multilevel_Louvain.p'
            with path.open('rb') as f:
                cached = pickle.load(f)
            leaf, labels = verify_hg(cached)
            raw = nx.Graph()
            raw.add_nodes_from(leaf.nodes)
            raw.add_edges_from((u, v, {'weight': d['edge_weight']}) for u, v, d in leaf.edges(data=True))
            low, high = get_coarsened_graphs(raw, 2, coarsening_alg='Louvain', louvain_seed=1234)
            proposed = nx.get_node_attributes(low, 'parent_cluster')
            ari = adjusted_rand_score(labels, [proposed[i] for i in range(len(labels))])
            with contextlib.redirect_stdout(io.StringIO()):
                fresh = graph_to_hierarchical_graph(raw, 2, order, coarsening_alg='Louvain',
                                                    louvain_seed=1234, level_startFromRoot=False, g_id=f'test{i}')
            fresh_leaf, _ = verify_hg(fresh)
            assert leaf.number_of_nodes() == fresh_leaf.number_of_nodes()
            assert leaf.number_of_edges() == fresh_leaf.number_of_edges()
            assert nx.weisfeiler_lehman_graph_hash(leaf) == nx.weisfeiler_lehman_graph_hash(fresh_leaf)
            results.append((ari, len(set(labels)), high.number_of_nodes()))
        scores = np.asarray(results)
        print(f'{name}: {len(results)} author/new hierarchies passed weight and mapping checks; '
              f'partition ARI min/median/max={scores[:,0].min():.3f}/{np.median(scores[:,0]):.3f}/{scores[:,0].max():.3f}; '
              f'mean communities cached/new={scores[:,1].mean():.2f}/{scores[:,2].mean():.2f}', flush=True)


if __name__ == '__main__':
    main()
