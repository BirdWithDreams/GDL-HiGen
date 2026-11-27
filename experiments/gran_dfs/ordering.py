"""Deterministic DFS ordering of the existing split's leaf graphs."""
import hashlib

import networkx as nx
import numpy as np


def dfs_order(adjacency):
    """Apply GRAN's degree-rooted DFS with ties broken by BFSDC leaf index."""
    graph = nx.from_numpy_array(adjacency)
    components = sorted(nx.connected_components(graph), key=lambda nodes: (-len(nodes), min(nodes)))
    order = []
    for component in components:
        subgraph = graph.subgraph(component)
        root = min(component, key=lambda node: (-subgraph.degree(node), node))
        # Node and edge insertion in from_numpy_array is ascending. This fixes
        # traversal ties without depending on NetworkX subgraph iteration order.
        canonical = nx.Graph()
        canonical.add_nodes_from(sorted(component))
        canonical.add_edges_from(sorted((min(a, b), max(a, b)) for a, b in subgraph.edges()))
        order.extend(nx.dfs_preorder_nodes(canonical, source=root))
    return np.asarray(order, dtype=np.int64)


def reordered(adjacency):
    order = dfs_order(adjacency)
    if sorted(order.tolist()) != list(range(len(adjacency))):
        raise ValueError('DFS traversal did not visit every node exactly once')
    return adjacency[np.ix_(order, order)], order


def hash_adjacency(adjacency):
    return hashlib.sha256(adjacency.tobytes()).hexdigest()
