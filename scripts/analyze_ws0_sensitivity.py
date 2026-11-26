"""Read-only SC0 seed/symmetry pilot on existing WS p=0 training sources."""
import contextlib
import glob
import io
import json
import pickle
from pathlib import Path

import networkx as nx
import numpy as np
from sklearn.metrics import adjusted_rand_score

from utils.dataset.graph_corsening import best_spectral_partition

OUT = Path('reports/hierarchy-sensitivity')
SEEDS = [7001, 7002, 7003, 7004, 7005, 7006]


def groups(labels):
    return tuple(sorted(tuple(i for i, x in enumerate(labels) if x == c)
                        for c in sorted(set(labels))))


def canonical_dihedral(partition, n):
    candidates = []
    for sign in (1, -1):
        for shift in range(n):
            transformed = [tuple(sorted((sign * v + shift) % n for v in group))
                           for group in partition]
            candidates.append(tuple(sorted(transformed)))
    return min(candidates)


def signature(g, partition):
    labels = {v: i for i, block in enumerate(partition) for v in block}
    coarse = nx.Graph()
    for i, block in enumerate(partition):
        coarse.add_node(i, size=len(block), internal=0)
    weights = {}
    for u, v in g.edges:
        a, b = sorted((labels[u], labels[v]))
        weights[a, b] = weights.get((a, b), 0) + 1
    for (a, b), weight in weights.items():
        coarse.add_edge(a, b, weight=weight)
        if a == b:
            coarse.nodes[a]['internal'] = weight
    return coarse, weights


def same_coarse(a, b):
    return nx.is_isomorphic(a, b,
        node_match=lambda x, y: x['size'] == y['size'] and x['internal'] == y['internal'],
        edge_match=lambda x, y: x['weight'] == y['weight'])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cache = Path(glob.glob('data/ws/ws120_n30_k4_p000/*/manifest.json')[0]).parent
    manifest = json.loads((cache / 'manifest.json').read_text())
    with (cache / 'raw_graphs.pickle').open('rb') as stream:
        originals = pickle.load(stream)
    selected = manifest['splits']['train'][:3]
    result = {'cache': str(cache), 'source_ids': selected, 'seeds': SEEDS, 'graphs': []}
    for source_id in selected:
        g = originals[source_id]
        assert len(g) == 30 and g.number_of_edges() == 60
        entries, coarses = [], []
        for seed in SEEDS:
            with contextlib.redirect_stdout(io.StringIO()):
                assignment = best_spectral_partition(g, 3, 7, random_state=seed)
            labels = [assignment[v] for v in sorted(g)]
            partition = groups(labels)
            coarse, weights = signature(g, partition)
            within = sum(w for (a, b), w in weights.items() if a == b)
            mod = nx.community.modularity(g, [set(b) for b in partition])
            entries.append({'seed': seed, 'labels': labels,
                'sizes': sorted(map(len, partition)), 'communities': len(partition),
                'within_edges': within, 'between_edges': 60 - within,
                'modularity': mod, 'canonical_dihedral': canonical_dihedral(partition, 30),
                'coarse_nodes': coarse.number_of_nodes(), 'coarse_edges': coarse.number_of_edges(),
                'coarse_selfloops': nx.number_of_selfloops(coarse),
                'coarse_weighted_degree': sorted(dict(coarse.degree(weight='weight')).values())})
            coarses.append(coarse)
        pairs = []
        for i in range(len(SEEDS)):
            for j in range(i+1, len(SEEDS)):
                pairs.append({'seeds': [SEEDS[i], SEEDS[j]],
                    'ari': float(adjusted_rand_score(entries[i]['labels'], entries[j]['labels'])),
                    'dihedral_equivalent': entries[i]['canonical_dihedral'] == entries[j]['canonical_dihedral'],
                    'coarse_isomorphic': same_coarse(coarses[i], coarses[j])})
        for entry in entries:
            del entry['labels']
            del entry['canonical_dihedral']
        result['graphs'].append({'source_id': source_id, 'partitions': entries, 'pairs': pairs})
    (OUT / 'phase1.json').write_text(json.dumps(result, indent=2) + '\n')
    for row in result['graphs']:
        pairs = row['pairs']
        print(row['source_id'], 'ARI', round(float(np.mean([p['ari'] for p in pairs])), 3),
              'dihedral', sum(p['dihedral_equivalent'] for p in pairs), '/', len(pairs),
              'coarse iso', sum(p['coarse_isomorphic'] for p in pairs), '/', len(pairs),
              'size sets', sorted(set(tuple(p['sizes']) for p in row['partitions'])))

if __name__ == '__main__':
    main()
