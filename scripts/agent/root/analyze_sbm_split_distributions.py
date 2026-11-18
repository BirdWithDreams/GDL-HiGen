"""Compare the fixed SBM splits with their full collection and random splits."""

import argparse
import csv
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.spatial.distance import cdist
from utils.eval_helper import orca, spectral_worker


GROUPS = ('train', 'validation', 'test')
PAIRS = ((0, 1), (0, 2), (1, 2))
FEATURES = {
    'nodes': 'Nodes', 'edges': 'Edges', 'mean_degree': 'Mean degree',
    'clustering': 'Average clustering', 'communities': 'Louvain communities',
    'within_density': 'Density within communities', 'between_density': 'Density between communities',
    'spectral_gap': 'Normalized Laplacian gap', 'triangles_per_node': 'Triangles per node',
}


def write_csv(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def holm(probabilities):
    order = np.argsort(probabilities)
    adjusted = np.maximum.accumulate([(len(order)-rank)*probabilities[index] for rank, index in enumerate(order)])
    result = np.empty(len(order))
    result[order] = np.minimum(adjusted, 1)
    return result


def extract(root):
    records, statistics = [], {key: [] for key in ('degree', 'clustering', 'orbit', 'spectral')}
    for split, folder in zip(GROUPS, ('train', 'dev', 'test')):
        for path in sorted((root / f'model_higen_{folder}_BFSDC_precompute').glob('*.p')):
            with path.open('rb') as file:
                hierarchy = pickle.load(file)[0]
            coarse, graph = hierarchy.to_networkx(level='all')
            degree = np.array(nx.degree_histogram(graph), dtype=float)
            clustering = np.array(list(nx.clustering(graph).values()))
            spectrum = np.linalg.eigvalsh(nx.normalized_laplacian_matrix(graph, weight=None).toarray())
            orbit = orca(graph).mean(axis=0)
            parts = {}
            for node, data in graph.nodes(data=True):
                parts.setdefault(int(data['part_id_of_node']), []).append(node)
            within = sum(graph.subgraph(nodes).number_of_edges() for nodes in parts.values())
            possible_within = sum(len(nodes)*(len(nodes)-1)/2 for nodes in parts.values())
            possible_between = len(graph)*(len(graph)-1)/2 - possible_within
            records.append({'id': hierarchy.leaf_graph().id, 'split': split, 'nodes': len(graph),
                'edges': graph.number_of_edges(), 'mean_degree': float(degree @ np.arange(len(degree)) / len(graph)),
                'clustering': float(clustering.mean()), 'communities': len(parts),
                'within_density': within/max(possible_within, 1),
                'between_density': (graph.number_of_edges()-within)/max(possible_between, 1),
                'spectral_gap': float(spectrum[1]), 'triangles_per_node': float(orbit[3]/3)})
            statistics['degree'].append(degree/degree.sum())
            histogram = np.histogram(clustering, bins=100, range=(0, 1))[0].astype(float)
            statistics['clustering'].append(histogram/histogram.sum())
            statistics['orbit'].append(orbit)
            statistics['spectral'].append(spectral_worker(graph))
    if len(records) != 200 or len({row['id'] for row in records}) != 200:
        raise ValueError('Expected all 200 distinct SBM graphs')
    kernels = {}
    for metric, samples in statistics.items():
        matrix = np.zeros((200, max(len(value) for value in samples)))
        for index, value in enumerate(samples):
            matrix[index, :len(value)] = value
        sigma = {'degree': 1, 'clustering': .1, 'orbit': 30, 'spectral': 1}[metric]
        distances = cdist(matrix, matrix, metric='cityblock') / 2
        kernels[metric] = np.exp(-distances**2/(2*sigma**2))
    return records, kernels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--permutations', type=int, default=2000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    records, kernels = extract(Path('data/paper_candidates/SBM'))
    labels = np.array([GROUPS.index(row['split']) for row in records])
    counts = np.bincount(labels)
    if counts.tolist() != [128, 32, 40]:
        raise ValueError('Unexpected split sizes')
    features = np.array([[row[key] for key in FEATURES] for row in records])
    orders = [np.argsort(features[:, column]) for column in range(features.shape[1])]
    ends = [np.r_[np.flatnonzero(np.diff(features[order, column])), len(records)-1]
            for column, order in enumerate(orders)]

    def distances(assignment):
        weights = np.column_stack([assignment == index for index in range(3)]) / counts
        mmd = []
        for kernel in kernels.values():
            means = weights.T @ kernel @ weights
            mmd.extend(means[a, a]+means[b, b]-2*means[a, b] for a, b in PAIRS)
        ks = []
        for order, end in zip(orders, ends):
            cdf = np.cumsum(np.column_stack([assignment[order] == index for index in range(3)]), axis=0)[end] / counts
            ks.extend(float(np.max(np.abs(cdf[:, a]-cdf[:, b]))) for a, b in PAIRS)
        return np.array(mmd), np.array(ks)

    observed_mmd, observed_ks = distances(labels)
    rng = np.random.default_rng(20261108)
    null_mmd, null_ks = zip(*(distances(rng.permutation(labels)) for _ in range(args.permutations)))
    null_mmd, null_ks = np.array(null_mmd), np.array(null_ks)
    comparisons = []
    for family, names, observed, null in [('MMD', list(kernels), observed_mmd, null_mmd),
                                           ('KS', list(FEATURES), observed_ks, null_ks)]:
        probabilities = (1+(null >= observed-1e-12).sum(axis=0))/(args.permutations+1)
        adjusted = holm(probabilities)
        for index, value in enumerate(observed):
            a, b = PAIRS[index % 3]
            comparisons.append({'family': family, 'statistic': names[index//3], 'split_a': GROUPS[a],
                'split_b': GROUPS[b], 'observed': float(value), 'random_split_mean': float(null[:, index].mean()),
                'random_split_q95': float(np.quantile(null[:, index], .95)),
                'random_split_percentile': float(100*np.mean(null[:, index] <= value)),
                'permutation_p': float(probabilities[index]), 'holm_p': float(adjusted[index])})
    summary = []
    for split in (*GROUPS, 'all'):
        subset = records if split == 'all' else [row for row in records if row['split'] == split]
        for key in FEATURES:
            values = np.array([row[key] for row in subset])
            summary.append({'split': split, 'statistic': key, 'count': len(subset), 'mean': float(values.mean()),
                'sd': float(values.std(ddof=1)), 'median': float(np.median(values)),
                'q10': float(np.quantile(values, .1)), 'q90': float(np.quantile(values, .9))})
    whole = []
    for metric, kernel in kernels.items():
        for index, split in enumerate(GROUPS):
            subset = np.flatnonzero(labels == index)
            whole.append({'metric': metric, 'split': split, 'mmd_to_whole': float(
                kernel[np.ix_(subset, subset)].mean()+kernel.mean()-2*kernel[subset].mean())})
    write_csv(args.output/'graph_statistics.csv', records)
    write_csv(args.output/'distribution_summary.csv', summary)
    write_csv(args.output/'split_comparisons.csv', comparisons)
    write_csv(args.output/'whole_collection_mmd.csv', whole)
    (args.output/'results.json').write_text(json.dumps({'summary': summary, 'comparisons': comparisons,
        'mmd_to_whole': whole, 'permutations': args.permutations, 'permutation_seed': 20261108,
        'method': 'Compare fixed 128/32/40 split with random assignments of the same sizes. Holm correction within the 12 MMD tests and within the 27 scalar KS tests. Whole-collection comparisons are descriptive because the collection contains each split.'}, indent=2))

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    figure, axes = plt.subplots(3, 3, figsize=(13, 10), constrained_layout=True)
    colors = {'all': '#555555', 'train': '#2377b4', 'validation': '#df752b', 'test': '#289873'}
    for axis, (key, title) in zip(axes.flat, FEATURES.items()):
        for split in ('all', *GROUPS):
            values = np.sort([row[key] for row in records if split == 'all' or row['split'] == split])
            x, count = np.unique(values, return_counts=True)
            axis.step(x, count.cumsum()/len(values), where='post', color=colors[split],
                      linewidth=2 if split=='all' else 1.5, linestyle='--' if split=='all' else '-',
                      label=f'{split.title()} (n={len(values)})')
        axis.set(title=title, ylabel='Cumulative fraction', ylim=(0, 1.03))
        axis.grid(alpha=.17)
    figure.legend(*axes.flat[0].get_legend_handles_labels(), loc='outside lower center', ncol=4, frameon=False)
    figure.suptitle('SBM graph distributions by split and full collection', fontsize=15)
    figure.savefig(args.output/'split_distributions.png', dpi=180)
    figure.savefig(args.output/'split_distributions.pdf')
    print('SUMMARY', json.dumps(summary), flush=True)
    print('COMPARISONS', json.dumps(comparisons), flush=True)


if __name__ == '__main__':
    main()
