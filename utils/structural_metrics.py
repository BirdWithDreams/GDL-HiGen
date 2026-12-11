"""Small dependency-light topology comparisons; no DGL or sample filtering."""
from collections import defaultdict
import math

import networkx as nx
import numpy as np

from utils.dataset.watts_strogatz import graph_properties


def binary_projection(graph):
    """Copy all nodes and positive-weight edges; never mutate weighted artifacts."""
    projected = nx.Graph()
    projected.add_nodes_from(graph.nodes())
    for u, v, data in graph.edges(data=True):
        weight = float(data.get('edge_weight', data.get('weight', 1.)))
        if not math.isfinite(weight):
            raise ValueError('Cannot project nonfinite weights')
        if weight > 0:
            projected.add_edge(u, v)
    return projected


def community_properties(graph):
    """Deterministic greedy modularity communities of the binary topology."""
    if graph.number_of_edges() == 0:
        communities = [{node} for node in graph]
        modularity = 0.
    else:
        communities = list(nx.community.greedy_modularity_communities(graph, weight=None))
        modularity = nx.community.modularity(graph, communities, weight=None)
    return {'community_count': len(communities),
            'largest_community_size': max(map(len, communities), default=0),
            'modularity': float(modularity)}


def compare_graph_sets(reference, generated):
    """Explicit binary projection, all samples included, no size matching."""
    from scipy.stats import wasserstein_distance

    reference = [binary_projection(g) for g in reference]
    generated = [binary_projection(g) for g in generated]
    def summary(graphs):
        sizes = [len(g) for g in graphs]
        return {
            'count': len(graphs), 'nodes_mean': float(np.mean(sizes)),
            'nodes_std': float(np.std(sizes)), 'nodes_min': min(sizes), 'nodes_max': max(sizes),
            'node_count_distribution': {str(n): sizes.count(n) / len(sizes) for n in sorted(set(sizes))},
            'mean_degree': float(np.mean([sum(dict(g.degree()).values()) / len(g) for g in graphs])),
            'connectivity_fraction': float(np.mean([nx.is_connected(g) for g in graphs])),
            'mean_clustering': float(np.mean([nx.average_clustering(g, weight=None) for g in graphs])),
        }
    return {
        'mmd2_degree': histogram_mmd(reference, generated, 'degree'),
        'mmd2_clustering': histogram_mmd(reference, generated, 'clustering'),
        'node_count_wasserstein': float(wasserstein_distance([len(g) for g in reference], [len(g) for g in generated])),
        'reference_summary': summary(reference), 'generated_summary': summary(generated),
    }


def validate_hierarchy(levels):
    if len(levels) != 2:
        raise ValueError('Expected coarse and leaf graphs')
    coarse, leaf = levels
    for graph in levels:
        if graph.is_directed() or graph.is_multigraph() or len(graph) == 0:
            raise ValueError('Expected nonempty undirected graph')
        for _, _, attributes in graph.edges(data=True):
            weight = float(attributes['edge_weight'])
            if not math.isfinite(weight) or weight <= 0 or not weight.is_integer():
                raise ValueError(f'Invalid weight: {weight}')
    if nx.number_of_selfloops(leaf):
        raise ValueError('Forbidden leaf self-loops')
    children = nx.get_node_attributes(coarse, 'child_nodes')
    flat = [int(node) for group in children.values() for node in group]
    if set(children) != set(coarse) or sorted(flat) != sorted(leaf):
        raise ValueError('Hierarchy children do not partition leaf nodes')
    parent = {int(node): int(group) for group, nodes in children.items() for node in nodes}
    if any(int(leaf.nodes[node]['part_id_of_node']) != parent[node] for node in leaf):
        raise ValueError('Leaf parent attributes disagree with coarse children')
    aggregate = defaultdict(float)
    for u, v, data in leaf.edges(data=True):
        aggregate[tuple(sorted((parent[u], parent[v])))] += float(data['edge_weight'])
    expected = {tuple(sorted((u, v))): float(data['edge_weight'])
                for u, v, data in coarse.edges(data=True)}
    if dict(aggregate) != expected:
        raise ValueError(f'Hierarchy weight mismatch: {dict(aggregate)} != {expected}')
    return dict(graph_properties(leaf), leaf_self_loops=0, hierarchy_weights_match=True,
                weight_sum=sum(float(d['edge_weight']) for _, _, d in leaf.edges(data=True)),
                max_weight=max((float(d['edge_weight']) for _, _, d in leaf.edges(data=True)), default=0))


def histogram_mmd(reference, generated, kind, bins=100, sigma=1.):
    """Biased MMD², k(x,y)=exp(-TV(normalized histograms)²/(2*sigma²))."""
    if sigma <= 0 or bins <= 0:
        raise ValueError('Positive kernel bandwidth and bin count required')
    if not reference or not generated or any(len(g) == 0 for g in reference + generated):
        raise ValueError('Nonempty sets of nonempty graphs required; no filtering is performed')
    if kind == 'degree':
        width = 1 + max(max(dict(g.degree()).values()) for g in reference + generated)
        hist = lambda g: np.bincount(list(dict(g.degree()).values()), minlength=width).astype(float)
    elif kind == 'clustering':
        hist = lambda g: np.histogram(list(nx.clustering(g, weight=None).values()), bins=bins, range=(0, 1))[0].astype(float)
    else:
        raise ValueError(kind)
    def vectors(graphs):
        values = [hist(graph) for graph in graphs]
        return np.stack([value / value.sum() for value in values])
    a, b = vectors(reference), vectors(generated)
    def kernel(x, y):
        tv = np.abs(x[:, None, :] - y[None, :, :]).sum(axis=-1) / 2
        return np.exp(-(tv ** 2) / (2 * sigma ** 2))
    return float(kernel(a, a).mean() + kernel(b, b).mean() - 2 * kernel(a, b).mean())
