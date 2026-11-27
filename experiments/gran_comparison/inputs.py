"""Prepare and audit the common ordered ENZYMES input for both models."""
import argparse
import json
from pathlib import Path
import pickle
import shutil
import subprocess
import sys

import numpy as np
import yaml

from experiments.partial_ordering.prepare import BASE, BASE_CONFIG, digest, identity, inventory, write_json
from scripts.audit_confirmatory_orderings import load_cache

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
UPSTREAM = 'fc9c04a3f002c55acf892f864c03c6040947bc6b'
ORDER_SEEDS = (6578, 6579, 6580)
TRAIN_SEEDS = (1234, 1235, 1236)
GEN_SEEDS = (1234, 1235, 1236)
EPOCHS = (400, 600, 800, 1000)
SAMPLE_COUNT = 112
METRICS = ('degree', 'clustering', 'orbit', 'spectral')
DECISION = {'material_mmd': 0.005, 'bootstrap_draws': 20000, 'bootstrap_seed': 84217,
            'percentiles': [2.5, 97.5]}
SPLITS = ('train', 'dev', 'test')
ORDERS = {'bfsdc': None, **{f'order_{seed}': seed for seed in ORDER_SEEDS}}


def load_graph(path):
    with path.open('rb') as stream:
        graph, = pickle.load(stream)
    return graph


def leaf_adjacency(graph):
    adjacency = graph[-1].adj(True).detach().cpu().numpy()
    if (adjacency.ndim != 2 or adjacency.shape[0] < 2
            or not np.array_equal(adjacency, adjacency.T)
            or np.any(np.diag(adjacency)) or not np.isin(adjacency, (0, 1)).all()):
        raise ValueError(f'Expected a simple undirected binary leaf adjacency: {graph[-1].id}')
    return adjacency.astype(np.uint8)


def adjacency_hash(adjacency):
    import hashlib

    return hashlib.sha256(adjacency.tobytes()).hexdigest()


def ordered_inventory(cache):
    manifest = json.loads((cache / 'split_manifest.json').read_text())
    records = {}
    for split in SPLITS:
        prefix = f'model_higen_{split}_BFSDC_precompute'
        entries = {}
        for path in sorted((cache / prefix).glob('*.p')):
            graph = load_graph(path)
            adjacency = leaf_adjacency(graph)
            gid = str(graph[-1].id)
            entries[str(path.relative_to(cache))] = {
                'id': gid, 'adjacency_sha256': adjacency_hash(adjacency), 'nodes': len(adjacency),
            }
        ids = [entry['id'] for entry in entries.values()]
        if len(ids) != len(set(ids)) or set(ids) != set(manifest['splits'][split]):
            raise ValueError(f'{split} differs from the shared split: {cache}')
        records[split] = entries
    return records


def prepare(output):
    if output.exists() or output in (ROOT, *ROOT.parents):
        raise ValueError(f'Use a new input directory: {output}')
    # Verify that the canonical source cache still matches the archived audit.
    baseline_manifest, _, base_audit = load_cache(ROOT / BASE)
    archived = json.loads((ROOT / 'results/confirmatory_global_split_audit_20261117.json').read_text())['baseline']
    if any(archived[k] != base_audit[k] for k in ('manifest_sha256', 'cache_inventory_sha256')) or baseline_manifest['seed'] != 1234:
        raise ValueError('Baseline cache differs from the archived topology audit')
    output.mkdir(parents=True)
    baseline = output / 'bfsdc'
    shutil.copytree(ROOT / BASE, baseline / 'enzyme')
    config = yaml.safe_load((ROOT / BASE_CONFIG).read_text())
    config['dataset']['data_path'] = str(baseline) + '/'
    (baseline / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    for order, seed in ORDERS.items():
        if seed is None:
            continue
        subprocess.run([sys.executable, '-m', 'experiments.global_ordering.prepare', '--seed', str(seed),
                        '--output', str(output / order)], cwd=ROOT, check=True)
    command = [sys.executable, 'scripts/audit_confirmatory_orderings.py', '--baseline', str(baseline / 'enzyme'),
               '--source', 'data/enzyme', '--output', str(output / 'split_audit.json')]
    for name in ORDERS:
        if name != 'bfsdc':
            command.extend(['--arm', f'{name}={output / name / "enzyme"}'])
    with (output / 'split_audit.log').open('x') as log:
        subprocess.run(command, cwd=ROOT, check=True, stdout=log)
    arms = {}
    for order, seed in ORDERS.items():
        arm = output / order
        cache = arm / 'enzyme'
        write_json(arm / 'ordered_graphs.json', ordered_inventory(cache))
        arms[order] = {
            'ordering_seed': seed, 'ordered_graphs_sha256': digest(arm / 'ordered_graphs.json'),
            'higen_config_sha256': digest(arm / 'config.yaml'),
            'cache_sha256': identity(inventory(cache)),
            'permutation_manifest_sha256': digest(arm / 'permutations.json') if seed is not None else None,
        }
    write_json(output / 'inputs.json', {'split_seed': 1234, 'upstream_gran': UPSTREAM, 'arms': arms,
               'split_audit_sha256': digest(output / 'split_audit.json'),
               'gran_config_sha256': digest(HERE / 'config.yaml')})
    print(f'Prepared and audited {len(ORDERS)} arms: {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.output.resolve())


if __name__ == '__main__':
    main()
