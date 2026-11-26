"""Exact binary isomorphism diversity; WL hashes only accelerate bucketing."""
from collections import defaultdict
import hashlib
import json

import networkx as nx

from utils.structural_metrics import binary_projection


def graph_signature(graph, weighted=False):
    edges = []
    for u, v, data in graph.edges(data=True):
        edge = [min(int(u), int(v)), max(int(u), int(v))]
        if weighted:
            edge.append(float(data.get('edge_weight', data.get('weight', 1.))))
        edges.append(edge)
    return hashlib.sha256(json.dumps({'nodes': sorted(map(int, graph)),
                                     'edges': sorted(edges)}, sort_keys=True).encode()).hexdigest()


def structural_diversity(weighted_graphs):
    projected = [binary_projection(g) for g in weighted_graphs]
    buckets = defaultdict(list)
    class_sizes = []
    for graph in projected:
        key = (len(graph), graph.number_of_edges(),
               nx.weisfeiler_lehman_graph_hash(graph, iterations=5))
        matched = False
        for representative, class_id in buckets[key]:
            if nx.vf2pp_is_isomorphic(graph, representative):
                class_sizes[class_id] += 1
                matched = True
                break
        if not matched:
            class_id = len(class_sizes)
            class_sizes.append(1)
            buckets[key].append((graph, class_id))
    total = len(projected)
    return {
        'samples': total,
        'unique_labeled_weighted': len({graph_signature(g, weighted=True) for g in weighted_graphs}),
        'unique_labeled_binary': len({graph_signature(g) for g in projected}),
        'exact_binary_isomorphism_classes': len(class_sizes),
        'binary_isomorphism_class_sizes': sorted(class_sizes, reverse=True),
        'largest_topology_class_fraction': max(class_sizes, default=0) / total if total else 0.,
        'definition': 'All nodes retained; positive-edge binary projection; exact unweighted isomorphism '
                      'within size/edge/WL-hash buckets. Weighted/labeled uniqueness is separate.',
    }
