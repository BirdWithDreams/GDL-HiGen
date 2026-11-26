"""Audit and export all nine runs, seed-level metrics, aggregation and diversity."""
import csv
import hashlib
from importlib.metadata import distributions
import json
from pathlib import Path
import pickle
import lzma
import platform
import shutil
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import networkx as nx

from utils.graph_diversity import structural_diversity
from utils.structural_metrics import binary_projection


ROOT = Path('reports/ws-multiseed-2026-11-13')
LABELS = ('p000', 'p010', 'p100')
COLORS = ('#3568a6', '#d47a26', '#388862')


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    started = time.perf_counter()
    protocol = json.loads((ROOT / 'protocol.json').read_text())
    dataset_audit = json.loads((ROOT / 'dataset-audit.json').read_text())
    commands = json.loads((ROOT / 'commands.json').read_text())
    rows, details, initial_hashes = [], {}, []
    for run in protocol['runs']:
        name = f'{run["condition"]}-seed{run["training_seed"]}'
        directory = Path(run['run_dir'])
        output = directory / '-generation60'
        evaluation = json.loads((ROOT / f'{name}-evaluation.json').read_text())
        with (directory / 'train_stats.p').open('rb') as stream:
            stats = pickle.load(stream)
        assert stats['optimizer_steps'] == 1260
        initial_hashes.append(stats['initial_materialized_parameter_sha256'])
        provenance = json.loads((directory / 'data_provenance.json').read_text())
        assert provenance == json.loads((output / 'data_provenance.json').read_text())
        manifest = json.loads((ROOT / f'{run["condition"]}-manifest.json').read_text())
        for split, ids in manifest['splits'].items():
            expected = [f'{manifest["identity"]["name"]}_{i:04d}' for i in ids]
            assert provenance[split] == expected
        assert list(map(len, [provenance[k] for k in ('train', 'dev', 'test')])) == [84, 12, 24]
        assert provenance['generation_statistics_fit_ids'] == provenance['train']
        assert evaluation['reference_ids'] == manifest['splits']['test']
        assert evaluation['reference_count'] == 24 and evaluation['generated_count'] == 60
        sampling = json.loads((output / 'sampling_rng_audit.json').read_text())
        assert sampling['sampling_seed'] == run['sampling_seed']
        assert sampling['seed_resets_in_graph_loop'] == 0
        batches = sampling['batches']
        assert len(batches) == 60
        assert len({b['torch_rng_before'] for b in batches}) == 60
        assert all(b['torch_rng_before'] != b['torch_rng_after'] for b in batches)
        assert all(batches[i]['torch_rng_after'] == batches[i+1]['torch_rng_before'] for i in range(59))
        artifact = output / 'gen_graphs_epoch_0000030.pickle.xz'
        before = checksum(artifact)
        with lzma.open(artifact, 'rb') as stream:
            weighted = pickle.load(stream)
        diversity = structural_diversity([hg[-1] for hg in weighted])
        hg_communities = []
        for levels in weighted:
            groups = {}
            for node, data in levels[-1].nodes(data=True):
                groups.setdefault(int(data['part_id_of_node']), set()).add(node)
            groups = list(groups.values())
            hg_communities.append((len(groups), max(map(len, groups)),
                                   nx.community.modularity(binary_projection(levels[-1]), groups, weight=None)))
        assert checksum(artifact) == before
        trace = json.loads((output / 'generation_size_trace.json').read_text())
        assert len(trace['samples']) == 60 and {s['sampled_leaf_nodes'] for s in trace['samples']} == {30}
        g = evaluation['generated_summary']
        row = {**{key: run[key] for key in ('p', 'replicate', 'training_seed', 'sampling_seed')},
               'degree_mmd2': evaluation['mmd2_degree'], 'clustering_mmd2': evaluation['mmd2_clustering'],
               'nodes_mean': g['nodes_mean'], 'nodes_sd_within_run': g['nodes_std'],
               'nodes_min': g['nodes_min'], 'nodes_max': g['nodes_max'],
               'mean_degree': g['mean_degree'], 'mean_clustering': g['mean_clustering'],
               'node_count_w1': evaluation['node_count_wasserstein'],
               'connectivity_fraction': g['connectivity_fraction'],
               'valid_hierarchies': evaluation['valid_count'], 'generated': len(weighted),
               'binary_edges_mean': float(np.mean([x['edges'] for x in evaluation['generated']])),
               'weighted_mass_mean': float(np.mean([sum(float(d['edge_weight']) for _,_,d in hg[-1].edges(data=True)) for hg in weighted])),
               'max_edge_weight': max(float(d['edge_weight']) for hg in weighted for _,_,d in hg[-1].edges(data=True)),
               'topology_classes': diversity['exact_binary_isomorphism_classes'],
               'unique_labeled_weighted': diversity['unique_labeled_weighted'],
               'unique_labeled_binary': diversity['unique_labeled_binary'],
               'largest_topology_class_fraction': diversity['largest_topology_class_fraction'],
               'hg_community_count_mean': float(np.mean([c[0] for c in hg_communities])),
               'hg_largest_community_mean': float(np.mean([c[1] for c in hg_communities])),
               'hg_partition_modularity_mean': float(np.mean([c[2] for c in hg_communities])),
               'greedy_community_count_mean': float(np.mean([g['community_count'] for g in evaluation['generated']])),
               'greedy_largest_community_mean': float(np.mean([g['largest_community_size'] for g in evaluation['generated']])),
               'greedy_modularity_mean': float(np.mean([g['modularity'] for g in evaluation['generated']])),
               'epoch1_loss': stats['epoch_mean_loss'][0], 'epoch30_loss': stats['epoch_mean_loss'][-1],
               'optimizer_steps': stats['optimizer_steps'], 'training_seconds': stats['training_seconds'],
               'train_process_seconds': next(r['seconds'] for r in commands if r['log'] == name+'-train.log'),
               'generation_process_seconds': next(r['seconds'] for r in commands if r['log'] == name+'-generate.log')}
        rows.append(row)
        details[name] = {'row': row, 'diversity': diversity,
                         'weighted_sha256': before, 'checkpoint_sha256': checksum(directory / 'model_snapshot_0000030.pth'),
                         'initial_parameter_sha256': initial_hashes[-1],
                         'epoch_losses': stats['epoch_mean_loss'], 'epoch_seconds': stats['epoch_seconds'],
                         'node_count_distribution': g['node_count_distribution'],
                         'rng_continuity_verified': True, 'root_target_30_verified': True,
                         'partitions_completed': all(p['is_completed'] for sample in trace['samples'] for level in sample['partitions'] for p in level)}
        for path, suffix in [(directory / 'config.yaml', 'checkpoint-config.yaml'),
                             (directory / 'data_provenance.json', 'data-provenance.json'),
                             (output / 'sampling_rng_audit.json', 'rng-audit.json'),
                             (output / 'generation_size_trace.json', 'size-trace.json')]:
            shutil.copy(path, ROOT / f'{name}-{suffix}')
        (ROOT / 'per-run-details.json').write_text(json.dumps(details, indent=2)+'\n')
        print(name, 'audited, topology classes:', row['topology_classes'], flush=True)
    assert len(set(initial_hashes)) == 9
    assert sum(r['optimizer_steps'] for r in rows) == 11340
    aggregation = {}
    fields = ('degree_mmd2', 'clustering_mmd2', 'nodes_mean', 'mean_degree', 'mean_clustering',
              'node_count_w1', 'connectivity_fraction', 'topology_classes', 'epoch30_loss')
    for label, p in zip(LABELS, (0., .1, 1.)):
        selected = [r for r in rows if r['p'] == p]
        aggregation[label] = {'p': p, 'runs': 3, **{field: {
            'mean': float(np.mean([r[field] for r in selected])),
            'sample_sd': float(np.std([r[field] for r in selected], ddof=1))} for field in fields}}
        cache = Path(dataset_audit[label]['cache_path'])
        with (cache / 'raw_graphs.pickle').open('rb') as stream:
            raw = pickle.load(stream)
        aggregation[label]['raw_diversity'] = structural_diversity(raw)
    with (ROOT / 'per-seed.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    (ROOT / 'aggregate.json').write_text(json.dumps(aggregation, indent=2)+'\n')
    aggregate_rows = [{'p': value['p'], **{f'{key}_{stat}': item[stat] for key,item in value.items()
                       if isinstance(item,dict) and 'mean' in item for stat in ('mean','sample_sd')}}
                      for value in aggregation.values()]
    with (ROOT / 'aggregate.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(aggregate_rows[0])); writer.writeheader(); writer.writerows(aggregate_rows)
    (ROOT / 'environment.txt').write_text('\n'.join(sorted(f'{d.metadata["Name"]}=={d.version}' for d in distributions()))+'\n')
    (ROOT / 'platform.txt').write_text(sys.version+'\n'+platform.platform()+'\n')
    plt.rcParams.update({'font.size': 10, 'axes.spines.right': False, 'axes.spines.top': False})
    fig, axes = plt.subplots(1, 3, figsize=(13,4), constrained_layout=True)
    for ax, field, title in zip(axes, ('degree_mmd2','clustering_mmd2','nodes_mean'),
                               ('Degree MMD² ↓','Clustering MMD² ↓','Generated mean nodes')):
        for x,(label,color) in enumerate(zip(LABELS,COLORS)):
            a=aggregation[label][field]
            vals=[r[field] for r in rows if r['p']==aggregation[label]['p']]
            ax.errorbar(x,a['mean'],yerr=a['sample_sd'],fmt='o',capsize=5,color=color,markersize=8)
            ax.scatter(x+np.array([-.09,0,.09]),vals,marker='x',color=color,zorder=4)
        ax.set(xticks=range(3),xticklabels=['0','0.1','1'],xlabel='Rewiring p',ylabel=title)
        if field=='nodes_mean': ax.axhline(30,color='black',linestyle='--',label='Real N=30'); ax.legend()
    fig.suptitle('WS validation · 120 source graphs · 3 model seeds · 1,260 updates/model\nDots/error bars: mean ± sample SD; crosses: individual runs')
    fig.savefig(ROOT/'comparison.png',dpi=180); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,3.8),constrained_layout=True)
    for ax,label,color in zip(axes,LABELS,COLORS):
        for run in [r for r in protocol['runs'] if r['condition']==label]:
            name=f'{label}-seed{run["training_seed"]}'
            ax.plot(np.arange(1,31)*42,details[name]['epoch_losses'],label=f'seed {run["training_seed"]}')
        ax.set(title=f'p={run["p"]}',xlabel='Optimizer steps',ylabel='Epoch mean train NLL'); ax.legend(fontsize=8)
    fig.savefig(ROOT/'training_loss.png',dpi=180); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,3.8),constrained_layout=True)
    for ax,label in zip(axes,LABELS):
        for run in [r for r in protocol['runs'] if r['condition']==label]:
            name=f'{label}-seed{run["training_seed"]}'
            dist=details[name]['node_count_distribution']
            x=sorted(map(int,dist)); y=np.cumsum([dist[str(n)] for n in x])
            ax.step(x,y,where='post',label=f'seed {run["training_seed"]}',marker='o')
        ax.axvline(30,color='black',linestyle='--'); ax.set(title=f'p={run["p"]}',xlabel='Generated leaf nodes',ylabel='Empirical CDF',ylim=(0,1.05)); ax.legend(fontsize=8)
    fig.savefig(ROOT/'node_distributions.png',dpi=180); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,3.8),constrained_layout=True)
    for ax,field,title in zip(axes,('sc0_count','sc0_largest','sc0_modularity'),('SC0 community count','Largest SC0 community','SC0 modularity')):
        values=[[r[field] for r in dataset_audit[label]['raw_communities']] for label in LABELS]
        ax.boxplot(values,tick_labels=['0','0.1','1']); ax.set(xlabel='Rewiring p',ylabel=title)
    fig.savefig(ROOT/'raw_organization.png',dpi=180); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,3.8),constrained_layout=True)
    for ax,field,title,target in zip(axes,('topology_classes','mean_degree'),
                                   ('Distinct binary topologies / 60','Generated mean degree'),(60,4)):
        for x,(label,color) in enumerate(zip(LABELS,COLORS)):
            selected=[r[field] for r in rows if r['p']==aggregation[label]['p']]
            ax.scatter(x+np.array([-.09,0,.09]),selected,color=color,marker='x',s=55)
        ax.axhline(target,color='black',linestyle='--')
        ax.set(xticks=range(3),xticklabels=['0','0.1','1'],xlabel='Rewiring p',ylabel=title)
    fig.suptitle('Diversity and degree diagnostics · individual models')
    fig.savefig(ROOT/'diversity_degree.png',dpi=180); plt.close(fig)
    (ROOT/'summary-runtime.json').write_text(json.dumps({'seconds':time.perf_counter()-started},indent=2)+'\n')
    print(json.dumps(aggregation,indent=2),flush=True)
