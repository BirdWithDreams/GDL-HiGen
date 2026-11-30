"""Run the matched augmentation study on CPU; resume completed cells safely."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
import platform
from pathlib import Path
import subprocess
import sys
import zipfile

import yaml
from experiments.augmentation.preflight_inputs import verify, identity, inventory
from experiments.augmentation.prepare_orderings import KINDS, SEEDS as ORDER_SEEDS, digest
from experiments.community_block_resume import completed_training, finished_evaluation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from run_record import source_files
from evaluation_audit import evaluation_settings

TRAIN_SEEDS = (1234, 1235, 1236)
AUG_SEEDS = (9101, 9102, 9103)
EPOCHS = (400, 600, 800, 1000)
METRICS = ('degree', 'clustering', 'orbit', 'spectral')
CONFIG = ROOT / 'configs/higen_Enz_confirmatory_bfsdc.yaml'
SOURCE = ROOT / 'data/confirmatory_split/enzyme'
LOCK_FD = None


def next_attempt(parent, prefix):
    parent.mkdir(parents=True, exist_ok=True)
    number = 1
    while (parent / f'{prefix}_{number:04}').exists() or (parent / f'{prefix}_{number:04}.log').exists():
        number += 1
    return parent / f'{prefix}_{number:04}'


def run_command(command, log_path):
    # The child inherits the locked descriptor, so a killed coordinator cannot
    # allow a second invocation while its training or evaluation child survives.
    if LOCK_FD is None:
        raise RuntimeError('Study lock must be held while running commands')
    with log_path.open('x') as log:
        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                pass_fds=(LOCK_FD,),
                                env={**os.environ, 'OMP_NUM_THREADS': '1', 'PYTHONUNBUFFERED': '1',
                                     'HIGEN_STUDY_LOCK_FD': str(LOCK_FD)})
    if result.returncode:
        raise RuntimeError(f'Command failed with exit {result.returncode}; see {log_path}')


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with path.open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write('\n')


def verify_source_archive(path, expected):
    with zipfile.ZipFile(path) as archive:
        files = {name: hashlib.sha256(archive.read(name)).hexdigest() for name in archive.namelist()}
    if files != expected:
        raise ValueError('Study source archive is missing, incomplete or changed')


def freeze(inputs):
    movement = verify(inputs, SOURCE)
    config = yaml.safe_load(CONFIG.read_text())
    train, model, data = config['train'], config['model'], config['dataset']
    if (train['max_epoch'] != 1000 or train['snapshot_epoch'] != 200 or train['is_resume']
            or train['num_workers'] != 0 or model['is_connected_graph']
            or model['gen_completion'] != 'NumEdges_None' or model['to_joint_aug_bp'].lower() != 'all'
            or data['is_overwrite_precompute'] or data.get('within_community_augmentation_seed') is not None
            or (ROOT / data['data_path'] / data['name']).resolve() != SOURCE.resolve()):
        raise ValueError('Base configuration differs from the augmentation protocol')
    extra = sorted(p for p in (ROOT / 'experiments/augmentation').glob('*.py'))
    extra += [ROOT / 'experiments/community_block_resume.py', ROOT / 'experiments/global_ordering/prepare.py',
              ROOT / 'experiments/partial_ordering/prepare.py', ROOT / 'experiments/partial_ordering/ordering.py',
              ROOT / 'experiments/augmentation/README.md', ROOT / 'protocol.md']
    sources = sorted(set(source_files()) | set(extra))
    packages = sorted(f'{d.metadata.get("Name", "unknown")}=={d.version}' for d in importlib.metadata.distributions())
    return {'protocol': 'within_augmentation_v1', 'input_path': str(inputs),
            'split_audit': digest(inputs / 'split_audit.json'), 'targets_audit': digest(inputs / 'targets_audit.json'),
            'movement': movement, 'cache_identity': identity(inventory(SOURCE)),
            'config': digest(CONFIG), 'source': {str(p.relative_to(ROOT)): digest(p) for p in sources},
            'packages_sha256': hashlib.sha256('\n'.join(packages).encode()).hexdigest(),
            'python': sys.version, 'platform': platform.platform(), 'device': 'cpu'}


def checkpoint_hashes(run, seed):
    model = run / 'checkpoints/enzyme' / f'-seed_{seed}'
    return {str(epoch): digest(model / f'model_snapshot_{epoch:07}.pth') for epoch in EPOCHS}


def valid_training(run, seed, augmentation, frozen):
    if not completed_training(run):
        return False
    record = load(run / 'provenance/record.json')
    cfg = yaml.safe_load((run / 'input.yaml').read_text())
    base = yaml.safe_load(CONFIG.read_text())
    actual_seed = cfg.pop('seed')
    cfg.pop('exp_dir')
    actual_augmentation = cfg['dataset'].pop('within_community_augmentation_seed', None)
    base.pop('seed'); base.pop('exp_dir')
    if (cfg != base or actual_seed != seed or actual_augmentation != augmentation
            or record['seed_roles'] != {'training': seed, 'augmentation': augmentation,
                                       'permutation': None, 'generation': None, 'split': 1234}
            or record['input_config_sha256'] != digest(run / 'input.yaml')
            or record['cache_inventory_sha256'] != identity(load(run / 'provenance/cache_inventory.json'))
            or record['source_zip_sha256'] != digest(run / 'provenance/source.zip')
            or record['source_files'] != {str(p.relative_to(ROOT)): frozen['source'][str(p.relative_to(ROOT))]
                                           for p in source_files()}
            or Path(record['cache_path']).resolve() != SOURCE.resolve()
            or record['platform'] != frozen['platform'] or record['python'] != frozen['python']
            or record['gpu_argument'] != -1):
        raise ValueError(f'Training provenance differs: {run}')
    # Provenance inventories include split_manifest.json; compare directly against all cache files.
    recorded = load(run / 'provenance/cache_inventory.json')
    current = {str(p.relative_to(SOURCE)): digest(p) for p in SOURCE.rglob('*') if p.is_file() and not p.is_symlink()}
    if recorded != current:
        raise ValueError(f'Training cache changed: {run}')
    packages = (run / 'provenance/packages.txt').read_text().rstrip('\n')
    if hashlib.sha256(packages.encode()).hexdigest() != frozen['packages_sha256']:
        raise ValueError(f'Training packages differ: {run}')
    with zipfile.ZipFile(run / 'provenance/source.zip') as archive:
        archived = {name: hashlib.sha256(archive.read(name)).hexdigest() for name in archive.namelist()}
    if archived != record['source_files']:
        raise ValueError(f'Training source archive differs: {run}')
    post = load(run / 'provenance/post_run/record.json')
    for field, filename in [('runtime_config_sha256', 'runtime_config.yaml'), ('loader_order_sha256', 'loaded_graph_order.json')]:
        if post.get(field) is None or post[field] != digest(run / 'provenance/post_run' / filename):
            raise ValueError(f'Missing or altered runtime evidence: {run}')
    loaded = load(run / 'provenance/post_run/loaded_graph_order.json')
    runtime = yaml.safe_load((run / 'provenance/post_run/runtime_config.yaml').read_text())
    if (runtime['seed'] != seed or runtime['dataset'].get('within_community_augmentation_seed') != augmentation
            or runtime['train']['max_epoch'] != 1000 or runtime['train']['num_workers'] != 0):
        raise ValueError(f'Runtime augmentation or training settings differ: {run}')
    split = load(SOURCE / 'split_manifest.json')['splits']
    if loaded['device'] != 'cpu' or any(
            len(loaded['splits'][name]) != len(split[name])
            or {item['id'] for item in loaded['splits'][name]} != set(split[name])
            for name in ('train', 'dev', 'test')):
        raise ValueError(f'Runtime device or split IDs differ: {run}')
    return True


def verified_evaluation(directory, binding):
    receipt = directory / 'binding.json'
    if not receipt.exists():
        return False
    saved = load(receipt)
    if saved['binding'] != binding:
        return False
    if not finished_evaluation(directory):
        raise ValueError(f'Evaluation completeness changed: {directory}')
    results = load(directory / 'results.json')
    audit = load(directory / 'audit.json')
    if audit['settings'] != evaluation_settings(yaml.safe_load(CONFIG.read_text())):
        raise ValueError(f'MMD settings differ from the protocol: {directory}')
    selected = min(EPOCHS, key=lambda e: sum(row['scores'][m] for row in results['validation'][str(e)] for m in METRICS))
    if results['selected_epoch'] != selected or results['kernel'] != 'gaussian_tv':
        raise ValueError('Invalid validation checkpoint selection')
    files = [directory / 'results.json', directory / 'audit.json']
    files += [directory / f'epoch_{epoch}_seed_{seed}' / f'gen_graphs_epoch_{epoch:07}.pickle.xz'
              for epoch in EPOCHS for seed in TRAIN_SEEDS]
    if saved['files'] != {str(p.relative_to(directory)): digest(p) for p in files}:
        raise ValueError(f'Evaluation files changed: {directory}')
    return True


def run_model(directory, seed, augmentation, frozen):
    directory.mkdir(parents=True, exist_ok=True)
    run = None
    for attempt in sorted(directory.glob('train_*')):
        candidate = attempt / f'seed_{seed}'
        if candidate.is_dir() and valid_training(candidate, seed, augmentation, frozen):
            run = candidate
    if run is None:
        attempt = next_attempt(directory, 'train')
        command = [sys.executable, str(ROOT / 'scripts/train_seeds.py'), '--config', str(CONFIG),
                   '--seeds', str(seed), '--gpu', '-1', '--output', str(attempt)]
        if augmentation is not None:
            command += ['--augmentation-seeds', str(augmentation)]
        run_command(command, attempt.with_suffix('.log'))
        run = attempt / f'seed_{seed}'
        if not valid_training(run, seed, augmentation, frozen):
            raise ValueError(f'Training incomplete: {run}')
    return run


def run_evaluation(directory, run, seed):
    hashes = checkpoint_hashes(run, seed)
    binding = {'training': str(run), 'checkpoint_sha256': hashes}
    for evaluation in sorted(directory.glob('mmd_*')):
        if verified_evaluation(evaluation, binding):
            return evaluation
    evaluation = next_attempt(directory, 'mmd')
    run_command([sys.executable, str(ROOT / 'scripts/evaluate_checkpoints.py'), '--config', str(run / 'input.yaml'),
                 '--model-dir', str(run / 'checkpoints/enzyme' / f'-seed_{seed}'),
                 '--epochs', ','.join(map(str, EPOCHS)), '--seeds', ','.join(map(str, TRAIN_SEEDS)),
                 '--output', str(evaluation)], evaluation.with_suffix('.log'))
    if not finished_evaluation(evaluation) or checkpoint_hashes(run, seed) != hashes:
        raise ValueError('Evaluation incomplete or checkpoints changed')
    files = [evaluation / 'results.json', evaluation / 'audit.json']
    files += [evaluation / f'epoch_{epoch}_seed_{s}' / f'gen_graphs_epoch_{epoch:07}.pickle.xz'
              for epoch in EPOCHS for s in TRAIN_SEEDS]
    write(evaluation / 'binding.json', {'binding': binding,
                                       'files': {str(p.relative_to(evaluation)): digest(p) for p in files}})
    verified_evaluation(evaluation, binding)
    return evaluation


def valid_conditional(path, checkpoint, cache, expected_ids):
    try:
        data = load(path)
        graphs = data['graphs']
        return (data['phase'] == 'test' and data['scoring_batch_size'] == 1
                and data['checkpoint_sha256'] == digest(checkpoint) and Path(data['cache']).resolve() == cache
                and {g['graph_id'] for g in graphs} == expected_ids and len(graphs) == len(expected_ids)
                and all(math.isfinite(g['conditional_loss_sum']) and math.isfinite(g['loss_per_leaf_node'])
                        and all(math.isfinite(v) for v in g['components'].values()) for g in graphs))
    except (ValueError, KeyError, TypeError, OSError):
        return False


def run_conditional(directory, run, evaluation, seed, inputs):
    selected = load(evaluation / 'results.json')['selected_epoch']
    checkpoint = run / 'checkpoints/enzyme' / f'-seed_{seed}' / f'model_snapshot_{selected:07}.pth'
    ids = set(load(SOURCE / 'split_manifest.json')['splits']['test'])
    caches = {'clean': SOURCE.resolve()}
    caches.update({f'{kind}_{order_seed}': (inputs / f'{kind}_{order_seed}/enzyme').resolve()
                   for kind in KINDS for order_seed in ORDER_SEEDS})
    results = {}
    for name, cache in caches.items():
        parent = directory / 'conditional' / name
        parent.mkdir(parents=True, exist_ok=True)
        chosen = None
        for receipt in sorted(parent.glob('attempt_*.json')):
            if valid_conditional(receipt, checkpoint, cache, ids):
                chosen = receipt
        if chosen is None:
            number = 1
            while (parent / f'attempt_{number:04}.json').exists() or (parent / f'attempt_{number:04}.log').exists():
                number += 1
            chosen = parent / f'attempt_{number:04}.json'
            run_command([sys.executable, str(ROOT / 'scripts/evaluate_conditional_loss.py'),
                         '--config', str(run / 'input.yaml'), '--checkpoint', str(checkpoint),
                         '--cache', str(cache), '--split', 'test', '--output', str(chosen)],
                        chosen.with_suffix('.log'))
            if not valid_conditional(chosen, checkpoint, cache, ids):
                raise ValueError(f'Incomplete conditional evaluation: {chosen}')
        results[name] = {'path': str(chosen), 'sha256': digest(chosen)}
    return results


def main():
    global LOCK_FD
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, default=ROOT / 'exp/augmentation_orderings_v2_20261129')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--arm', choices=('control', 'augmented'))
    p.add_argument('--seed', type=int, choices=TRAIN_SEEDS)
    p.add_argument('--check-only', action='store_true')
    args = p.parse_args()
    inputs, output = args.inputs.resolve(), args.output.resolve()
    if (output == ROOT or output in ROOT.parents or output == SOURCE.resolve()
            or output in SOURCE.resolve().parents or SOURCE.resolve() in output.parents
            or output == inputs or output in inputs.parents or inputs in output.parents):
        p.error('Study output must be separate from the repository root and input caches')
    frozen = freeze(inputs)
    print('Input, split, source and experiment protocol preflight passed', flush=True)
    if args.check_only:
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'study.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        LOCK_FD = lock.fileno()
        if (output / 'inputs.json').exists():
            if load(output / 'inputs.json') != frozen:
                raise ValueError('Frozen study inputs or environment changed')
        else:
            if not (output / 'source.zip').exists():
                with zipfile.ZipFile(output / 'source.zip', 'x', zipfile.ZIP_DEFLATED) as archive:
                    for name in frozen['source']:
                        archive.write(ROOT / name, name)
        verify_source_archive(output / 'source.zip', frozen['source'])
        if not (output / 'inputs.json').exists():
            write(output / 'inputs.json', frozen)
        for arm in (('control', 'augmented') if args.arm is None else (args.arm,)):
            for index, seed in enumerate(TRAIN_SEEDS):
                if args.seed is not None and seed != args.seed:
                    continue
                directory = output / arm / f'seed_{seed}'
                aug = AUG_SEEDS[index] if arm == 'augmented' else None
                print(f'Checking {arm} model {seed}', flush=True)
                run = run_model(directory, seed, aug, frozen)
                evaluation = run_evaluation(directory, run, seed)
                conditional = run_conditional(directory, run, evaluation, seed, inputs)
                result = {'training': str(run), 'evaluation': str(evaluation), 'conditional': conditional}
                receipt = directory / 'completed.json'
                if receipt.exists():
                    if load(receipt) != result:
                        raise ValueError(f'Completion receipt changed: {receipt}')
                else:
                    write(receipt, result)
                print(f'Completed {arm} model {seed}', flush=True)


if __name__ == '__main__':
    main()
