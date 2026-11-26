"""Read-only analysis of cached two-level training hierarchies."""
import glob
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score


ROOT = Path('reports/hierarchy-analysis')
PATHS = {
    'WS p=0': 'data/ws/ws120_n30_k4_p000',
    'WS p=0.1': 'data/ws/ws120_n30_k4_p010',
    'WS p=1': 'data/ws/ws120_n30_k4_p100',
    'BA': 'data/ba/ba120_n30_m2',
    'IMDB': 'data/imdb/cache/imdb_binary120',
}
QUALITY = {'WS p=0': (.67228, .76335, 42), 'WS p=0.1': (.25145, .31488, 33.66667),
           'WS p=1': (.02886, .02676, 32.33333), 'BA': (.08513, .06115, 33.33333),
           'IMDB': (.24574, .20566, 22.12222)}


def partition_metrics(hg):
    coarse, leaf = hg.to_networkx(level='all', add_child_cluster=True)
    children = [set(map(int, coarse.nodes[c]['child_nodes'])) for c in sorted(coarse)]
    assert sorted(v for group in children for v in group) == sorted(leaf)
    labels = {v: c for c, group in enumerate(children) for v in group}
    assert all(leaf.nodes[v]['part_id_of_node'] == labels[v] for v in leaf)
    assert nx.number_of_selfloops(leaf) == 0
    weight = {}
    within = 0
    for u, v, attr in leaf.edges(data=True):
        key = tuple(sorted((labels[u], labels[v])))
        weight[key] = weight.get(key, 0) + attr['edge_weight']
        within += labels[u] == labels[v]
    expected = {tuple(sorted((u, v))): attr['edge_weight'] for u, v, attr in coarse.edges(data=True)}
    assert weight == expected, (weight, expected)
    sizes = [len(c) for c in children]
    return {'communities': len(children), 'mean_size': float(np.mean(sizes)),
            'max_size': max(sizes), 'modularity': float(nx.community.modularity(leaf, children, weight=None)),
            'within_fraction': within / leaf.number_of_edges(), 'sizes': sizes,
            'nodes': len(leaf), 'edges': leaf.number_of_edges(), 'density': nx.density(leaf),
            'leaf': leaf, 'labels': labels}


def rerun_partition(g, seed):
    n = len(g)
    k_min, k_max = max(2, int(np.sqrt(n) * .7)), min(n, int(np.sqrt(n) * 1.3))
    adj = nx.to_numpy_array(g, nodelist=sorted(g), weight='edge_weight')
    best = (-float('inf'), None)
    for k in range(k_min, k_max + 1):
        labels = SpectralClustering(k, affinity='precomputed', n_init=1000,
                                    random_state=seed).fit_predict(adj)
        groups = [{v for v, label in zip(sorted(g), labels) if label == c} for c in range(k)]
        mod = nx.community.modularity(g, groups, weight=None)
        if mod > best[0]:
            best = (mod, labels)
    return best[1]


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    all_results = {}
    for name, base in PATHS.items():
        cache = Path(glob.glob(base + '/*/manifest.json')[0]).parent
        manifest = json.loads((cache / 'manifest.json').read_text())
        rows = []
        for i in manifest['splits']['train']:
            path = cache / f'hierarchy_{i:04d}_BFSDC.pickle'
            with path.open('rb') as f:
                hg = pickle.load(f)
            rows.append(partition_metrics(hg))
        order = np.argsort([r['edges'] for r in rows])
        selected = [int(order[j]) for j in [0, len(order)//2, -1]]
        stability = []
        for j in selected:
            row = rows[j]
            a = rerun_partition(row['leaf'], 7001)
            b = rerun_partition(row['leaf'], 7002)
            c = np.array([row['labels'][v] for v in sorted(row['leaf'])])
            stability.append({'train_index': manifest['splits']['train'][j], 'nodes': row['nodes'],
                              'edges': row['edges'], 'ari_seed_pair': float(adjusted_rand_score(a,b)),
                              'ari_cached_seed7001': float(adjusted_rand_score(c,a)),
                              'ari_cached_seed7002': float(adjusted_rand_score(c,b))})
        keys = ['communities','mean_size','max_size','modularity','within_fraction','nodes','edges','density']
        summary = {k: float(np.mean([r[k] for r in rows])) for k in keys}
        summary['size_distribution'] = [size for r in rows for size in r['sizes']]
        summary['stability'] = stability
        summary['quality'] = QUALITY[name]
        summary['train_count'] = len(rows)
        summary['cache'] = str(cache)
        all_results[name] = summary
    (ROOT / 'metrics.json').write_text(json.dumps(all_results, indent=2) + '\n')
    names = list(all_results)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    axs[0].boxplot([all_results[n]['size_distribution'] for n in names], tick_labels=names)
    axs[0].set_title('SC0 community size (training graphs)')
    axs[1].bar(names, [all_results[n]['modularity'] for n in names])
    axs[1].set_title('Mean partition modularity')
    axs[2].boxplot([[x['ari_seed_pair'] for x in all_results[n]['stability']] for n in names], tick_labels=names)
    axs[2].set_ylim(-.1, 1.05)
    axs[2].set_title('SC0 stability, ARI (3 graphs/condition)')
    for ax in axs:
        ax.tick_params(axis='x', rotation=25)
    fig.tight_layout()
    fig.savefig(ROOT / 'decompositions.png', dpi=180)
    print(json.dumps({n: {k: round(v, 4) for k,v in d.items() if isinstance(v, float)} for n,d in all_results.items()}, indent=2))


if __name__ == '__main__':
    main()
