"""Archive provenance, summarize fixed runs, and plot standalone preliminary figures."""
import csv
import hashlib
import json
from pathlib import Path
import pickle
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import yaml
from easydict import EasyDict

from utils.dataset.watts_strogatz import prepare_cache
from utils.structural_metrics import binary_projection, community_properties


ROOT = Path('reports/ws-preliminary-2026-11-13')
LABELS = ('p000', 'p010', 'p100')
COLORS = ('#3568a6', '#d47a26', '#388862')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    rows, details, losses, sc_stats = [], {}, [], []
    commands = json.loads((ROOT / 'commands.json').read_text())
    for label in LABELS:
        cfg = EasyDict(yaml.safe_load(Path(f'configs/ws_preliminary/higen_ws_{label}.yaml').read_text()))
        prepare_cache(cfg)
        cache = Path(cfg.dataset.data_path)
        manifest = json.loads((cache / 'manifest.json').read_text())
        assert manifest['identity'] == cfg.dataset.cache_identity
        run = Path('exp/ws_preliminary') / cfg.dataset.name / '-fixed240'
        generated = run / '-generation30'
        provenance = json.loads((run / 'data_provenance.json').read_text())
        assert provenance == json.loads((generated / 'data_provenance.json').read_text())
        for split, ids in manifest['splits'].items():
            assert provenance[split] == [f'{cfg.dataset.name}_{i:04d}' for i in ids]
        assert provenance['generation_statistics_fit_ids'] == provenance['train']
        assert all(not (set(provenance[a]) & set(provenance[b]))
                   for a, b in [('train', 'dev'), ('train', 'test'), ('dev', 'test')])
        with (run / 'train_stats.p').open('rb') as stream:
            stats = pickle.load(stream)
        assert stats['optimizer_steps'] == 240
        trace = json.loads((generated / 'generation_size_trace.json').read_text())
        assert len(trace['samples']) == 30
        assert {s['sampled_leaf_nodes'] for s in trace['samples']} == {30}
        evaluation = json.loads((ROOT / f'{label}-evaluation.json').read_text())
        assert evaluation['reference_ids'] == manifest['splits']['test']
        assert evaluation['reference_count'] == 3 and evaluation['generated_count'] == 30
        communities = []
        for index in range(30):
            with (cache / f'hierarchy_{index:04d}_BFSDC.pickle').open('rb') as stream:
                hg = pickle.load(stream)
            leaf = binary_projection(hg.to_networkx(level='leaf'))
            # Recover the actual SC0 partition from the HG, not a different detector.
            memberships = {}
            for node in leaf:
                part = hg[-1].part_id_of_node[node]
                memberships.setdefault(int(part), set()).add(node)
            groups = list(memberships.values())
            communities.append({'sample_id': index, 'sc0_community_count': len(groups),
                                'sc0_largest_community': max(map(len, groups)),
                                'sc0_modularity': nx.community.modularity(leaf, groups, weight=None),
                                'greedy_topology_communities': community_properties(leaf)})
        sc_stats.append(communities)
        row = {'p': cfg.dataset.ws.p, 'optimizer_steps': stats['optimizer_steps'],
               'epoch1_loss': stats['epoch_mean_loss'][0],
               'epoch20_loss': stats['epoch_mean_loss'][-1],
               'training_seconds': stats['training_seconds'],
               'train_process_seconds': next(r['seconds'] for r in commands if r['log'] == f'{label}-train.log'),
               'generation_process_seconds': next(r['seconds'] for r in commands if r['log'] == f'{label}-generate.log'),
               'generated': evaluation['generated_count'], 'valid': evaluation['valid_count'],
               'degree_mmd2': evaluation['mmd2_degree'], 'clustering_mmd2': evaluation['mmd2_clustering'],
               'node_count_w1': evaluation['node_count_wasserstein'],
               'generated_nodes_mean': evaluation['generated_summary']['nodes_mean'],
               'generated_nodes_min': evaluation['generated_summary']['nodes_min'],
               'generated_nodes_max': evaluation['generated_summary']['nodes_max'],
               'generated_mean_degree': evaluation['generated_summary']['mean_degree'],
               'generated_connected_fraction': evaluation['generated_summary']['connectivity_fraction'],
               'generated_clustering': evaluation['generated_summary']['mean_clustering'],
               'test_clustering': evaluation['reference_summary']['mean_clustering'],
               'raw_sc0_communities_mean': float(np.mean([c['sc0_community_count'] for c in communities])),
               'raw_sc0_largest_mean': float(np.mean([c['sc0_largest_community'] for c in communities])),
               'raw_sc0_modularity_mean': float(np.mean([c['sc0_modularity'] for c in communities]))}
        rows.append(row)
        losses.append(stats['epoch_mean_loss'])
        details[label] = {'row': row, 'cache_id': cfg.dataset.cache_id,
                          'raw_properties': manifest['graphs'], 'raw_communities': communities,
                          'data_provenance': provenance,
                          'node_count_distribution': evaluation['generated_summary']['node_count_distribution'],
                          'generation_weighted_sha256': digest(generated / 'gen_graphs_epoch_0000020.pickle.xz'),
                          'checkpoint_sha256': digest(run / 'model_snapshot_0000020.pth'),
                          'all_root_targets_30': True,
                          'all_partitions_completed': all(part['is_completed'] for sample in trace['samples']
                                                        for level in sample['partitions'] for part in level),
                          'epoch_mean_loss': stats['epoch_mean_loss'],
                          'epoch_seconds': stats['epoch_seconds']}
        for source, filename in [(cache / 'manifest.json', f'{label}-manifest.json'),
                                 (cache / 'last_preprocessing.json', f'{label}-preprocessing-last.json'),
                                 (generated / 'generation_size_trace.json', f'{label}-size-trace.json'),
                                 (run / 'config.yaml', f'{label}-checkpoint-config.yaml'),
                                 (run / 'data_provenance.json', f'{label}-data-provenance.json')]:
            shutil.copy(source, ROOT / filename)
    (ROOT / 'summary.json').write_text(json.dumps(details, indent=2) + '\n')
    with (ROOT / 'comparison.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    x = np.arange(3)
    axes[0].bar(x - .18, [r['degree_mmd2'] for r in rows], width=.36, label='Degree')
    axes[0].bar(x + .18, [r['clustering_mmd2'] for r in rows], width=.36, label='Clustering')
    axes[0].set(xticks=x, xticklabels=['0', '0.1', '1'], xlabel='Rewiring p', ylabel='Biased MMD² (lower is closer)')
    axes[0].legend()
    for label, color in zip(LABELS, COLORS):
        distribution = details[label]['node_count_distribution']
        axes[1].plot([int(n) for n in distribution], list(distribution.values()), 'o-',
                     label=f'p={details[label]["row"]["p"]}', color=color)
    axes[1].axvline(30, color='black', linestyle='--', label='Real: all 30')
    axes[1].set(xlabel='Leaf nodes', ylabel='Empirical probability', ylim=(0, 1.05))
    axes[1].legend(fontsize=8)
    axes[2].bar(x - .18, [r['test_clustering'] for r in rows], width=.36, label='Real test (n=3)')
    axes[2].bar(x + .18, [r['generated_clustering'] for r in rows], width=.36, label='Generated (n=30)')
    axes[2].set(xticks=x, xticklabels=['0', '0.1', '1'], xlabel='Rewiring p', ylabel='Mean binary clustering')
    axes[2].legend(fontsize=8)
    fig.suptitle('WS preliminary comparison · 240 optimizer steps · 30 generated / 3 test graphs')
    fig.savefig(ROOT / 'comparison.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
    for ax, field, ylabel in zip(axes, ('sc0_community_count', 'sc0_largest_community', 'sc0_modularity'),
                                ('SC0 community count', 'Largest SC0 community (nodes)', 'SC0 modularity')):
        ax.boxplot([[c[field] for c in cohort] for cohort in sc_stats], tick_labels=['0', '0.1', '1'])
        ax.set(xlabel='Rewiring p', ylabel=ylabel)
    fig.suptitle('Raw cohort organization · 30 source graphs per condition · actual SC0 partitions')
    fig.savefig(ROOT / 'raw_organization.png', dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for row, values, color in zip(rows, losses, COLORS):
        ax.plot(np.arange(1, 21) * 12, values, color=color, label=f'p={row["p"]}')
    ax.set(xlabel='Optimizer steps', ylabel='Epoch mean training NLL', title='Fixed training budget; final checkpoint only')
    ax.legend()
    fig.savefig(ROOT / 'training_loss.png', dpi=180)
    plt.close(fig)
    print(json.dumps(rows, indent=2))
