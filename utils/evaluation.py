"""Unified graph-generation evaluation metrics, baselines, and selection rules.

Supports the three evaluation protocols used in the final report:
- `gaussian_tv`: TV-based Gaussian MMD (degree, clustering, 4orbits, spectral),
  matching Table 1/2/3/4 (scaled by 1000 for SBM/Protein/Ego, unscaled for RQ4).
- `gaussian_emd`: EMD-based Gaussian MMD (degree, clustering, 4orbits, spectral),
  matching Table 3 for ENZYMES and Ego.
- `laplacian_tv_psd`: Positive-definite Laplacian L1 kernel MMD^2 (degree,
  clustering), Wasserstein-1 scalar distributions, BLISS exact-isomorphism
  diversity, and training-fitted ER / degree-preserving rewiring baselines (RQ5).
"""
from collections import defaultdict
import copy
import math
import random

import networkx as nx
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata, wasserstein_distance

from utils.eval_helper import (
    clustering_stats,
    degree_stats,
    orbit_stats_all,
    orca,
    simple_graph,
    spectral_stats,
    spectral_worker,
)
from utils.structural_metrics import binary_projection, histogram_mmd

TV_SIGMAS = {
    'degree': 1.0,
    'clustering': 0.1,
    '4orbits': 30.0,
    'spectral': 1.0,
}


def canonical_signature(graph):
    """Exact unlabeled simple-graph canonical signature using igraph BLISS."""
    import igraph as ig

    g = simple_graph(graph)
    nodes = list(g)
    mapping = {node: i for i, node in enumerate(nodes)}
    h = ig.Graph(n=len(g), edges=[(mapping[u], mapping[v]) for u, v in g.edges()])
    h = h.permute_vertices(h.canonical_permutation())
    edges = tuple(sorted(tuple(sorted(e)) for e in h.get_edgelist()))
    return (len(g), edges)


def compute_diversity(graphs, train_graphs=None):
    """Exact non-isomorphic uniqueness and optional training-set memorization."""
    classes = defaultdict(int)
    gen_sigs = []
    for g in graphs:
        sig = canonical_signature(g)
        classes[sig] += 1
        gen_sigs.append(sig)
    count = len(graphs)
    result = {
        'samples': count,
        'unique_graphs': len(classes),
        'uniqueness_fraction': len(classes) / count if count else 0.0,
        'class_sizes': sorted(classes.values(), reverse=True),
    }
    if train_graphs is not None:
        train_sigs = {canonical_signature(g) for g in train_graphs}
        copies = sum(1 for sig in gen_sigs if sig in train_sigs)
        result['train_copies'] = copies
        result['novel_fraction'] = (count - copies) / count if count else 0.0
    return result


def tv_features(graphs, metrics=None):
    metrics = list(metrics or TV_SIGMAS.keys())
    rows = {m: [] for m in metrics}
    for graph in graphs:
        g = simple_graph(graph)
        if 'degree' in rows:
            deg = np.asarray(nx.degree_histogram(g), dtype=float)
            rows['degree'].append(deg / max(deg.sum(), 1.0))
        if 'clustering' in rows:
            clus = np.histogram(list(nx.clustering(g).values()), bins=100, range=(0, 1))[0].astype(float)
            rows['clustering'].append(clus / max(clus.sum(), 1.0))
        if '4orbits' in rows:
            rows['4orbits'].append(orca(g).mean(axis=0))
        if 'spectral' in rows:
            rows['spectral'].append(spectral_worker(g))
    matrices = {}
    for name, items in rows.items():
        width = max((len(r) for r in items), default=1)
        mat = np.zeros((len(items), width), dtype=float)
        for i, r in enumerate(items):
            mat[i, :len(r)] = r
        matrices[name] = mat
    return matrices


def _tv_gram(a, b, sigma):
    width = max(a.shape[1], b.shape[1])
    if a.shape[1] < width:
        a = np.pad(a, ((0, 0), (0, width - a.shape[1])))
    if b.shape[1] < width:
        b = np.pad(b, ((0, 0), (0, width - b.shape[1])))
    return np.exp(-(cdist(a, b, metric='cityblock') / 2.0) ** 2 / (2.0 * sigma ** 2))


class TVMMDReference:
    """Cached Gaussian-TV reference feature matrices for fast repeated scoring."""

    def __init__(self, graphs, metrics=None):
        self.metrics = list(metrics or TV_SIGMAS.keys())
        self.features = tv_features(graphs, self.metrics)
        self.self_kernels = {
            m: _tv_gram(vals, vals, TV_SIGMAS[m]) for m, vals in self.features.items()
        }

    def score_features(self, gen_features, scale=1.0):
        out = {}
        for m in self.metrics:
            rr = self.self_kernels[m]
            gg = _tv_gram(gen_features[m], gen_features[m], TV_SIGMAS[m])
            rg = _tv_gram(self.features[m], gen_features[m], TV_SIGMAS[m])
            out[m] = float(scale * (rr.mean() + gg.mean() - 2.0 * rg.mean()))
        return out

    def score(self, gen_graphs, scale=1.0):
        return self.score_features(tv_features(gen_graphs, self.metrics), scale=scale)


def score_emd_mmd(ref_graphs, gen_graphs, metrics=('degree', 'clustering', '4orbits', 'spectral')):
    ref = [simple_graph(g) for g in ref_graphs]
    gen = [simple_graph(g) for g in gen_graphs]
    out = {}
    if 'degree' in metrics:
        out['degree'] = float(degree_stats(ref, gen, is_parallel=False, kernel='gaussian_emd'))
    if 'clustering' in metrics:
        out['clustering'] = float(clustering_stats(ref, gen, bins=100, is_parallel=False, kernel='gaussian_emd'))
    if '4orbits' in metrics:
        out['4orbits'] = float(orbit_stats_all(ref, gen, kernel='gaussian_emd'))
    if 'spectral' in metrics:
        out['spectral'] = float(spectral_stats(ref, gen, is_parallel=False, kernel='gaussian_emd'))
    return out


def _histograms(graphs, kind, bins=100):
    if kind == 'degree':
        width = 1 + max(max(dict(g.degree()).values(), default=0) for g in graphs)
        hists = [np.bincount(list(dict(g.degree()).values()), minlength=width).astype(float) for g in graphs]
    elif kind == 'clustering':
        hists = [
            np.histogram(list(nx.clustering(g, weight=None).values()), bins=bins, range=(0, 1))[0].astype(float)
            for g in graphs
        ]
    else:
        raise ValueError(f'Unknown histogram kind: {kind}')
    return np.stack([v / max(v.sum(), 1.0) for v in hists])


def laplacian_tv_mmd2(reference, generated, kind, bins=100, bandwidth=1.0):
    """Positive-definite Laplacian L1 kernel MMD^2: exp(-||p-q||_1 / (2*bandwidth))."""
    combined = reference + generated
    vectors = _histograms(combined, kind, bins=bins)
    k = np.exp(-cdist(vectors, vectors, 'cityblock') / (2.0 * bandwidth))
    n = len(reference)
    return float(k[:n, :n].mean() + k[n:, n:].mean() - 2.0 * k[:n, n:].mean())


def graph_scalars(graph):
    n = len(graph)
    return {
        'nodes': n,
        'edges': graph.number_of_edges(),
        'density': float(nx.density(graph)) if n > 1 else 0.0,
        'mean_degree': float(sum(dict(graph.degree()).values()) / n) if n else 0.0,
        'mean_clustering': float(nx.average_clustering(graph, weight=None)) if n else 0.0,
        'triangles': int(sum(nx.triangles(graph).values()) // 3) if n else 0,
        'connected': bool(nx.is_connected(graph)) if n else False,
    }


def score_psd_protocol(reference, samples, bandwidth=1.0, clustering_bins=100, train_graphs=None):
    """RQ5 evaluation: PSD Laplacian-TV MMD^2, W1 scalar stats, and BLISS diversity."""
    real = [binary_projection(copy.deepcopy(g)) for g in reference]
    gen = [binary_projection(copy.deepcopy(g)) for g in samples]
    result = {
        'degree': laplacian_tv_mmd2(real, gen, 'degree', bins=clustering_bins, bandwidth=bandwidth),
        'clustering': laplacian_tv_mmd2(real, gen, 'clustering', bins=clustering_bins, bandwidth=bandwidth),
        'historical_gaussian_tv_degree': float(histogram_mmd(real, gen, 'degree', bins=clustering_bins, sigma=1.0)),
        'historical_gaussian_tv_clustering': float(histogram_mmd(real, gen, 'clustering', bins=clustering_bins, sigma=1.0)),
    }
    a = [graph_scalars(g) for g in real]
    b = [graph_scalars(g) for g in gen]
    scalars = {}
    for key in ('nodes', 'density', 'mean_degree', 'mean_clustering', 'triangles'):
        av, bv = [r[key] for r in a], [r[key] for r in b]
        scalars[key] = {
            'reference_mean': float(np.mean(av)),
            'generated_mean': float(np.mean(bv)),
            'wasserstein_1': float(wasserstein_distance(av, bv)),
        }
    result['scalars'] = scalars
    result['connectivity_fraction'] = float(np.mean([r['connected'] for r in b]))
    result['diversity'] = compute_diversity(gen, train_graphs=train_graphs)
    return result


def random_baselines(training_graphs, seed, count, attempts_per_edge=20):
    """Generate ER and degree-preserving rewiring baselines fitted to training graphs."""
    rng = random.Random(seed)
    er, rewired = [], []
    for sample in range(count):
        source = binary_projection(copy.deepcopy(training_graphs[rng.randrange(len(training_graphs))]))
        graph_seed = seed * 1000 + sample
        er.append(nx.gnp_random_graph(len(source), nx.density(source), seed=graph_seed))
        g = source.copy()
        edges = list(g.edges())
        r = random.Random(graph_seed + 1000000000)
        attempts = attempts_per_edge * len(edges) if len(edges) > 1 else 0
        for _ in range(attempts):
            i, j = r.sample(range(len(edges)), 2)
            u, v = edges[i]
            x, y = edges[j]
            if r.randrange(2):
                u, v = v, u
            if r.randrange(2):
                x, y = y, x
            if len({u, v, x, y}) < 4 or g.has_edge(u, x) or g.has_edge(v, y):
                continue
            g.remove_edges_from([(u, v), (x, y)])
            g.add_edges_from([(u, x), (v, y)])
            edges[i] = (u, x)
            edges[j] = (v, y)
        rewired.append(g)
    return {'er': er, 'rewire': rewired}


def real_vs_real_reference(train_graphs, test_graphs, kernel='gaussian_tv',
                           metrics=None, scale=1000.0, num_draws=200, seed=1234):
    """Compute real-vs-real reference distribution between random train subsets and test."""
    sample_size = min(len(train_graphs), len(test_graphs))
    rng = np.random.default_rng(seed)
    if kernel == 'gaussian_tv':
        ref = TVMMDReference(test_graphs, metrics=metrics)
        train_feats = tv_features(train_graphs, ref.metrics)
        draws = []
        for _ in range(num_draws):
            idx = rng.choice(len(train_graphs), size=sample_size, replace=False)
            sub = {m: v[idx] for m, v in train_feats.items()}
            draws.append(ref.score_features(sub, scale=scale))
    elif kernel == 'laplacian_tv_psd':
        real_test = [binary_projection(copy.deepcopy(g)) for g in test_graphs]
        real_train = [binary_projection(copy.deepcopy(g)) for g in train_graphs]
        draws = []
        for _ in range(num_draws):
            idx = rng.choice(len(real_train), size=sample_size, replace=False)
            sub = [real_train[i] for i in idx]
            draws.append({
                'degree': laplacian_tv_mmd2(real_test, sub, 'degree'),
                'clustering': laplacian_tv_mmd2(real_test, sub, 'clustering'),
            })
    else:
        draws = []
        for _ in range(min(num_draws, 20)):
            idx = rng.choice(len(train_graphs), size=sample_size, replace=False)
            sub = [train_graphs[i] for i in idx]
            draws.append(score_emd_mmd(test_graphs, sub, metrics=metrics or ('degree', 'clustering', '4orbits', 'spectral')))
    summary = {}
    for m in draws[0]:
        vals = np.asarray([d[m] for d in draws], dtype=float)
        summary[m] = {
            'mean': float(vals.mean()),
            'std': float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            'p025': float(np.quantile(vals, 0.025)),
            'p975': float(np.quantile(vals, 0.975)),
        }
    return summary


def select_checkpoint(history, rule='rank_sum', metrics=None):
    """Select one checkpoint entry from validation history using `rule`.

    Each entry in `history` is a dict with `'step'` and `'validation'` (metric -> float).
    """
    if not history:
        return None
    metrics = list(metrics or history[0]['validation'].keys())
    if rule == 'rank_sum':
        ranks = [rankdata([row['validation'][m] for row in history]) for m in metrics]
        total_ranks = np.sum(ranks, axis=0)
        best_idx = int(min(range(len(history)), key=lambda i: (float(total_ranks[i]), history[i]['step'])))
        return dict(history[best_idx], rank_sum=float(total_ranks[best_idx]))
    if rule == 'mean_mmd':
        means = [float(np.mean([row['validation'][m] for m in metrics])) for row in history]
        best_idx = int(min(range(len(history)), key=lambda i: (means[i], history[i]['step'])))
        return dict(history[best_idx], mean_val_mmd=means[best_idx])
    if rule == 'final':
        return dict(history[-1])
    raise ValueError(f'Unknown checkpoint selection rule: {rule}')
