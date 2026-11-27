"""Run the three DFS GRAN baselines and their validation/test evaluations."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from experiments.gran_7layer import backends, evaluate as evaluator, run_study as base
from experiments.gran_7layer.inputs import EPOCHS, GEN_SEEDS, ROOT, SAMPLE_COUNT, TRAIN_SEEDS, digest, write_json
from experiments.gran_dfs.ordering import hash_adjacency, reordered

DEFAULT_INPUTS = ROOT / 'exp/gran_dfs_inputs_20261125'
DEFAULT_SMOKE = ROOT / 'exp/gran_dfs_diagnostics_verified_20261125'
PRIOR = ROOT / 'exp/gran_7layer_study_20261124'
HIGEN = ROOT / 'exp/gran_comparison_study_reuse_20261122'
MODULE = 'experiments.gran_dfs.run_study'


def read(path):
    return json.loads(path.read_text())


def verify_dfs(inputs):
    manifest = read(inputs / 'dfs_manifest.json')
    source = Path(manifest['inputs'])
    base.verify_inputs(source)
    if (digest(source / 'inputs.json') != manifest['source_inputs_sha256']
            or digest(source / 'split_audit.json') != manifest['split_audit_sha256']
            or digest(Path(manifest['arm']) / 'ordered_graphs.json') != manifest['source_ordered_graphs_sha256']):
        raise ValueError('Original dataset or split audit has changed')
    inventory, arrays = backends.read_arm(Path(manifest['arm']))
    for split, entries in arrays.items():
        if set(entries) != set(manifest['splits'][split]):
            raise ValueError(f'Unexpected {split} file set')
        for path, adjacency in entries.items():
            data = manifest['splits'][split][path]
            new, order = reordered(adjacency)
            if (data['id'] != inventory[split][path]['id'] or order.tolist() != data['old_indices_in_dfs_order']
                    or hash_adjacency(new) != data['ordered_adjacency_sha256']):
                raise ValueError(f'DFS adjacency changed: {path}')
    return manifest


def set_dfs_loader(manifest):
    original = backends.read_arm
    expected_arm = Path(manifest['arm'])
    def read_dfs(arm):
        if arm != expected_arm:
            raise ValueError('Unexpected DFS graph cache')
        inventory, arrays = original(arm)
        for split, entries in arrays.items():
            for path, adjacency in entries.items():
                data = manifest['splits'][split][path]
                new, order = reordered(adjacency)
                if order.tolist() != data['old_indices_in_dfs_order'] or hash_adjacency(new) != data['ordered_adjacency_sha256']:
                    raise ValueError(f'Unexpected DFS adjacency: {path}')
                entries[path] = new
        return inventory, arrays
    backends.read_arm = read_dfs
    evaluator.read_arm = read_dfs


def sources():
    return sorted(set(base.sources() + list(Path(__file__).parent.glob('*.py'))))


def plan(inputs, smoke):
    return {'input': str(inputs), 'manifest_sha256': digest(inputs / 'dfs_manifest.json'),
            'source': {str(p.relative_to(ROOT)): digest(p) for p in sources()},
            'environment': base.environment(), 'model': 'seven-layer GRAN', 'smoke': smoke,
            'training_seeds': [TRAIN_SEEDS[0]] if smoke else list(TRAIN_SEEDS),
            'generation_seeds': [GEN_SEEDS[0]] if smoke else list(GEN_SEEDS),
            'epochs': [1] if smoke else list(EPOCHS), 'samples': 3 if smoke else SAMPLE_COUNT}


def stage_command(stage, model, arm, path, seed, smoke, training=None, archive=None):
    command = [sys.executable, '-m', MODULE, stage, '--arm', str(arm), '--path', str(path),
               '--seed', str(seed), '--dfs-inputs', str(CURRENT_INPUTS)]
    if smoke:
        command.append('--smoke')
    if training is not None:
        command.extend(['--training', str(training)])
    return command


def verify_targets(manifest, output):
    arm = Path(manifest['arm'])
    ordered, arrays = backends.read_arm(arm)
    for path, adjacency in arrays['train'].items():
        new, order = reordered(adjacency)
        if np.array_equal(adjacency, new):
            continue
        config = backends.gran_config(output, TRAIN_SEEDS[0], [new])
        config.dataset.num_subgraph_batch = 1000
        ds = backends.SuppliedOrderGRANData(config, [new])
        row, = ds[0]
        expected = np.concatenate([new[n-1, :n] for n in row['subgraph_size']])
        if not np.array_equal(row['label'], expected) or not np.array_equal(row['adj'][0], np.tril(new, -1)):
            raise ValueError('GRAN dataset does not use the DFS order in adjacency and targets')
        return {'id': ordered['train'][path]['id'], 'prefix_count': len(row['subgraph_size']),
                'ordered_adjacency_sha256': hash_adjacency(new), 'old_indices_in_dfs_order': order.tolist()}
    raise ValueError('No changed training adjacency found for DFS loader test')


def study(args):
    global CURRENT_INPUTS
    inputs, output = args.inputs.resolve(), args.output.resolve()
    CURRENT_INPUTS = inputs
    manifest = verify_dfs(inputs)
    frozen = plan(inputs, args.smoke)
    if not args.smoke:
        smoke = args.smoke_dir.resolve()
        diagnostics = read(smoke / 'diagnostics.json')
        if (diagnostics['plan'] != plan(inputs, True)
                or diagnostics['targets_sha256'] != digest(smoke / 'targets.json')
                or diagnostics['completion_sha256'] != digest(smoke / 'gran/dfs/seed_1234/completed.json')):
            raise ValueError('DFS smoke artifacts do not match current code and inputs')
        receipt = read(smoke / 'gran/dfs/seed_1234/completed.json')
        training, evaluation = Path(receipt['training']), Path(receipt['evaluation'])
        trained = base.verify_training(training, Path(manifest['arm']), 'gran', TRAIN_SEEDS[0], (1,))
        base.verify_evaluation(evaluation, training, Path(manifest['arm']), 'gran', (1,), (GEN_SEEDS[0],), 3)
        if (trained['dfs_manifest_sha256'] != diagnostics['plan']['manifest_sha256']
                or read(evaluation / 'audit.json')['dfs_manifest_sha256'] != diagnostics['plan']['manifest_sha256']
                or receipt['checkpoint_sha256'] != trained['checkpoints']
                or receipt['audit_sha256'] != digest(evaluation / 'audit.json')
                or receipt['results_sha256'] != digest(evaluation / 'results.json')):
            raise ValueError('DFS smoke output changed after diagnostics')
        # Verify all saved seven-layer GRAN and HiGen evaluations before planning the comparison.
        from experiments.gran_comparison.analyze import collect
        from experiments.gran_7layer.analyze import collect_gran
        prior_plan, cells = collect(HIGEN)
        gran_plan = collect_gran(PRIOR, prior_plan, cells)
        current = base.frozen_plan(Path(manifest['inputs']), False)
        if (gran_plan['source_files'] != current['source_files']
                or gran_plan['environment']['packages'] != current['environment']['packages']
                or gran_plan['environment']['python'] != current['environment']['python']):
            raise ValueError('Seven-layer model source or Python packages differ from the prior study')
    if args.check_only:
        if (output / 'study.json').exists() and read(output / 'study.json') != frozen:
            raise ValueError('Existing study has different inputs, code or environment')
        print('Preflight passed. Three DFS GRAN training runs.')
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'study.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = output / 'study.json'
        if state.exists():
            if read(state) != frozen:
                raise ValueError('Study inputs, code or environment changed')
        else:
            with ZipFile(output / 'source.zip', 'x', ZIP_DEFLATED) as archive:
                for path in sources():
                    archive.write(path, str(path.relative_to(ROOT)))
            shutil.copyfile(inputs / 'dfs_manifest.json', output / 'dfs_manifest.json')
            write_json(state, frozen)
        if args.smoke and not (output / 'targets.json').exists():
            target_dir = output / 'target_check'
            target_dir.mkdir()
            write_json(output / 'targets.json', verify_targets(manifest, target_dir))
        base.stage_command = stage_command
        for seed in frozen['training_seeds']:
            base.run_pair(output / 'gran/dfs' / f'seed_{seed}', Path(manifest['arm']), 'gran',
                          seed, args.smoke, lock)
        if args.smoke and not (output / 'diagnostics.json').exists():
            write_json(output / 'diagnostics.json', {
                'plan': frozen, 'targets_sha256': digest(output / 'targets.json'),
                'completion_sha256': digest(output / 'gran/dfs/seed_1234/completed.json')})


def worker(args):
    torch.set_num_threads(backends.THREADS)
    backends.seed_all(args.seed)
    manifest = verify_dfs(args.dfs_inputs.resolve())
    set_dfs_loader(manifest)
    epochs, seeds, count = ((1,), (GEN_SEEDS[0],), 3) if args.smoke else (EPOCHS, GEN_SEEDS, SAMPLE_COUNT)
    arm, output = args.arm.resolve(), args.path.resolve()
    started = time.monotonic()
    if args.stage == 'train':
        output.mkdir(parents=True, exist_ok=False)
        backends.train_gran(arm, output, args.seed, epochs[-1], 1 if args.smoke else 200)
        loaded = base.loaded_order(output, arm)
        write_json(output / 'training.json', {
            'model': 'gran', 'training_seed': args.seed, 'arm': str(arm), 'epochs': list(epochs),
            'elapsed_seconds': time.monotonic() - started, 'epoch_graph_exposures': len(loaded['splits']['train']),
            'checkpoints': base.checkpoints(output, epochs), 'dfs_manifest_sha256': digest(args.dfs_inputs / 'dfs_manifest.json'),
            'loaded_graph_order_sha256': digest(output / 'loaded_graph_order.json'),
            'runtime_config_sha256': digest(output / 'runtime_config.yaml')})
    else:
        evaluator.evaluate('gran', args.training.resolve(), arm, output, epochs, seeds, count)
        audit_path = output / 'audit.json'
        audit = read(audit_path)
        audit['dfs_manifest_sha256'] = digest(args.dfs_inputs / 'dfs_manifest.json')
        audit_path.write_text(json.dumps(audit, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='stage', required=True)
    task = commands.add_parser('study')
    task.add_argument('--inputs', type=Path, default=DEFAULT_INPUTS)
    task.add_argument('--smoke-dir', type=Path, default=DEFAULT_SMOKE)
    task.add_argument('--output', type=Path, required=True)
    task.add_argument('--smoke', action='store_true')
    task.add_argument('--check-only', action='store_true')
    for stage in ('train', 'evaluate'):
        task = commands.add_parser(stage)
        task.add_argument('--arm', type=Path, required=True)
        task.add_argument('--path', type=Path, required=True)
        task.add_argument('--seed', type=int, required=True)
        task.add_argument('--dfs-inputs', type=Path, required=True)
        task.add_argument('--smoke', action='store_true')
        if stage == 'evaluate':
            task.add_argument('--training', type=Path, required=True)
    args = parser.parse_args()
    if args.stage == 'study':
        study(args)
    else:
        worker(args)


if __name__ == '__main__':
    main()
