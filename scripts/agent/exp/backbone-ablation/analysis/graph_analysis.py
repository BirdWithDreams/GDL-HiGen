"""Graph-level descriptors and model-behaviour metrics for the SBM backbone-ablation analysis.

Everything here is CPU-only and works on (coarse, leaf) networkx pairs, as produced by
HG.to_networkx(level='all') for both reference hierarchies and generated samples.
"""
from collections import Counter
import hashlib

import networkx as nx
import numpy as np
from scipy.stats import chi2

# SPECTRE SBM generator (Martinkus et al. 2022), used by the dataset: 2-5 blocks of 20-40 nodes,
# p_intra = 0.3, p_inter = 0.005.
P_INTRA, P_INTER = 0.3, 0.005


def simple(graph):
    graph = nx.Graph(graph)
    graph.remove_edges_from(list(nx.selfloop_edges(graph)))
    return graph


def partition_from_attribute(leaf):
    parts = {}
    for node, data in leaf.nodes(data=True):
        parts.setdefault(int(data.get('part_id_of_node', 0)), []).append(node)
    return list(parts.values())


def louvain(leaf, seed=0):
    if leaf.number_of_edges() == 0:
        return [[n] for n in leaf.nodes]
    return [list(c) for c in nx.community.louvain_communities(leaf, seed=seed)]


def block_estimates(graph, blocks):
    """Edge counts and densities per block pair (undirected, no self-loops)."""
    index = {node: b for b, nodes in enumerate(blocks) for node in nodes}
    k = len(blocks)
    counts = np.zeros((k, k))
    for u, v in graph.edges():
        a, b = index[u], index[v]
        counts[a, b] += 1
        if a != b:
            counts[b, a] += 1
    sizes = np.array([len(b) for b in blocks], dtype=float)
    intra_pairs = sizes * (sizes - 1) / 2
    inter_pairs = np.outer(sizes, sizes)
    p_intra = np.diag(counts) / np.maximum(intra_pairs, 1)
    off = counts.copy()
    np.fill_diagonal(off, 0)
    p_inter = off / np.maximum(inter_pairs, 1)
    return sizes, counts, p_intra, p_inter


def sbm_valid(graph, blocks, strict=True):
    """SPECTRE's is_sbm_graph Wald test, applied to a given partition.

    SPECTRE infers the partition with graph-tool's minimize_blockmodel_dl, which is unavailable here,
    so the partition is supplied (the model's own communities, or Louvain). Returns (valid, p_mean).
    """
    sizes, counts, p_intra, p_inter = block_estimates(graph, blocks)
    k = len(blocks)
    if strict and (k < 2 or k > 5 or (sizes > 40).any() or (sizes < 20).any()):
        return False, 0.0
    w_intra = (p_intra - P_INTRA) ** 2 / (p_intra * (1 - p_intra) + 1e-6)
    w_inter = (p_inter - P_INTER) ** 2 / (p_inter * (1 - p_inter) + 1e-6)
    w = w_inter.copy()
    np.fill_diagonal(w, w_intra)
    p = float((1 - chi2.cdf(np.abs(w), 1)).mean())
    return p > 0.9, p


def wl_vector(graph, iterations=3, dims=2 ** 14):
    """Hashed Weisfeiler-Lehman subtree histogram (degree as the initial label), L2-normalised."""
    labels = {n: str(d) for n, d in graph.degree()}
    vector = np.zeros(dims)
    for it in range(iterations + 1):
        for label in labels.values():
            h = int(hashlib.blake2b(f'{it}:{label}'.encode(), digest_size=8).hexdigest(), 16)
            vector[h % dims] += 1
        if it < iterations:
            labels = {n: hashlib.blake2b((labels[n] + '|' + ','.join(sorted(labels[m] for m in graph[n]))).encode(),
                                         digest_size=8).hexdigest() for n in graph.nodes}
    norm = np.linalg.norm(vector)
    return vector / norm if norm else vector


def degree_dispersion(graph, blocks):
    """Mean over communities (>= 10 nodes) of within-community degree variance / binomial variance.

    In an SBM, within-community degrees are Binomial(s - 1, p), so the ratio is about 1; values above 1
    mean over-dispersed (hub-like or uneven) within-community degrees.
    """
    ratios = []
    for nodes in blocks:
        s = len(nodes)
        if s < 10:
            continue
        deg = np.array([d for _, d in graph.subgraph(nodes).degree()], dtype=float)
        p = deg.sum() / (s * (s - 1))
        ratios.append(deg.var() / max((s - 1) * p * (1 - p), 1e-9))
    return float(np.mean(ratios)) if ratios else float('nan')


def describe(coarse, leaf):
    g = simple(leaf)
    n, m = g.number_of_nodes(), g.number_of_edges()
    components = [len(c) for c in nx.connected_components(g)] if n else [0]
    model_blocks = partition_from_attribute(leaf)
    louv_blocks = louvain(g)
    degrees = np.array([d for _, d in g.degree()], dtype=float)
    lap = nx.normalized_laplacian_matrix(g).toarray() if n > 1 else np.zeros((1, 1))
    eig = np.sort(np.linalg.eigvalsh(lap))
    out = {'nodes': n, 'edges': m, 'density': 2 * m / max(n * (n - 1), 1),
           'components': len(components), 'largest_component_fraction': max(components) / max(n, 1),
           'isolated_nodes': int((degrees == 0).sum()), 'leaf_self_loops': nx.number_of_selfloops(leaf),
           'degree_mean': float(degrees.mean()) if n else 0., 'degree_std': float(degrees.std()) if n else 0.,
           'degree_max': float(degrees.max()) if n else 0., 'clustering': nx.average_clustering(g) if n else 0.,
           'transitivity': nx.transitivity(g) if n else 0., 'spectral_gap': float(eig[1]) if len(eig) > 1 else 0.,
           'algebraic_multiplicity_zero': int((eig < 1e-8).sum()),
           'wl_hash': nx.weisfeiler_lehman_graph_hash(g, iterations=3)}
    for name, blocks in (('model', model_blocks), ('louvain', louv_blocks)):
        sizes, _, p_in, p_out = block_estimates(g, blocks)
        intra_edges = sum(g.subgraph(b).number_of_edges() for b in blocks)
        intra_pairs = float((sizes * (sizes - 1) / 2).sum())
        valid, p = sbm_valid(g, blocks)
        out.update({f'{name}_blocks': len(blocks), f'{name}_block_min': float(sizes.min()),
                    f'{name}_block_max': float(sizes.max()), f'{name}_block_sizes': sorted(int(s) for s in sizes),
                    f'{name}_p_in': intra_edges / max(intra_pairs, 1),
                    f'{name}_p_out': (m - intra_edges) / max(n * (n - 1) / 2 - intra_pairs, 1),
                    f'{name}_valid': bool(valid), f'{name}_wald_p': p,
                    f'{name}_modularity': nx.community.modularity(g, blocks) if m else 0.})
    out['degree_dispersion_model'] = degree_dispersion(g, model_blocks)
    out['degree_dispersion_louvain'] = degree_dispersion(g, louv_blocks)
    out['coarse_nodes'] = coarse.number_of_nodes() if coarse is not None else 0
    return out


DESCRIPTOR_KEYS = ['nodes', 'edges', 'degree_mean', 'degree_std', 'degree_max', 'clustering', 'transitivity',
                   'spectral_gap', 'louvain_blocks', 'louvain_block_min', 'louvain_block_max', 'louvain_p_in',
                   'louvain_p_out', 'louvain_modularity']


def descriptor_matrix(rows, keys=DESCRIPTOR_KEYS):
    return np.array([[float(r[k]) for k in keys] for r in rows])


def prdc(real, fake, k=5):
    """Precision, recall, density, coverage (Naeem et al. 2020) in a standardised descriptor space.

    Standardisation uses the real set only, so the generated set cannot rescale the space.
    """
    mu, sd = real.mean(0), real.std(0) + 1e-9
    r, f = (real - mu) / sd, (fake - mu) / sd
    rr = np.linalg.norm(r[:, None] - r[None], axis=-1)
    radius = np.sort(rr, axis=1)[:, k]  # k-th neighbour, excluding self at index 0
    rf = np.linalg.norm(r[:, None] - f[None], axis=-1)  # real x fake
    ff = np.linalg.norm(f[:, None] - f[None], axis=-1)
    fake_radius = np.sort(ff, axis=1)[:, k]
    fr = rf.T
    precision = float((fr < radius[None]).any(1).mean())
    recall = float((rf < fake_radius[None]).any(1).mean())
    density = float((fr < radius[None]).sum(1).mean() / k)
    coverage = float((rf.min(1) < radius).mean())
    return {'precision': precision, 'recall': recall, 'density': density, 'coverage': coverage}


def isomorphism_index(graphs):
    """WL-hash buckets for exact isomorphism look-ups."""
    buckets = {}
    for i, g in enumerate(graphs):
        buckets.setdefault(nx.weisfeiler_lehman_graph_hash(g, iterations=3), []).append(i)
    return buckets


def find_isomorphic(graph, graphs, buckets):
    for j in buckets.get(nx.weisfeiler_lehman_graph_hash(graph, iterations=3), []):
        if nx.is_isomorphic(graph, graphs[j]):
            return j
    return None


def uniqueness(graphs):
    classes = []
    for g in graphs:
        if not any(g.number_of_nodes() == c.number_of_nodes() and g.number_of_edges() == c.number_of_edges()
                   and nx.is_isomorphic(g, c) for c in classes):
            classes.append(g)
    return len(classes) / max(len(graphs), 1)


def histogram_tv(a, b, bins):
    ha = np.histogram(a, bins=bins)[0].astype(float)
    hb = np.histogram(b, bins=bins)[0].astype(float)
    return 0.5 * np.abs(ha / max(ha.sum(), 1) - hb / max(hb.sum(), 1)).sum()


def counter_tv(a, b):
    ca, cb = Counter(a), Counter(b)
    keys = set(ca) | set(cb)
    return 0.5 * sum(abs(ca[k] / max(len(a), 1) - cb[k] / max(len(b), 1)) for k in keys)
