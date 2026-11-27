"""Train and evaluate matched HiGen and GRAN arms with model-level restart."""
import argparse
import fcntl
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import time
from zipfile import ZIP_DEFLATED, ZipFile

import torch
import yaml

from experiments.community_block_resume import next_directory
from experiments.gran_comparison.archived import archived_baselines
from experiments.gran_comparison.backends import BATCH_SIZE, THREADS, seed_all, train_gran, train_higen
from experiments.gran_comparison.diagnostics import verify_targets
from experiments.gran_comparison.evaluate import evaluate
from experiments.gran_comparison.inputs import (
    DECISION, EPOCHS, GEN_SEEDS, HERE, METRICS, ORDERS, ORDER_SEEDS, ROOT, SAMPLE_COUNT, TRAIN_SEEDS, UPSTREAM,
    digest, identity, inventory, write_json,
)
from scripts.run_record import source_files

DEFAULT_INPUTS = ROOT / 'exp/gran_comparison_inputs_20261122'
DEFAULT_SMOKE = ROOT / 'exp/gran_comparison_diagnostics_reuse_20261122'
MODELS = ('higen', 'gran')
SMOKE_ORDER = f'order_{ORDER_SEEDS[0]}'


def read(path):
    return json.loads(path.read_text())


def sources():
    own = [path for path in HERE.glob('*.py') if path.name not in ('analyze.py', 'test_comparison.py')]
    own += list(HERE.glob('*.yaml')) + [
        path for path in (HERE / 'vendor').iterdir() if path.is_file()]
    preprocessing = [ROOT / 'experiments/global_ordering/prepare.py',
                     ROOT / 'experiments/global_ordering/run_study.py',
                     ROOT / 'experiments/partial_ordering/prepare.py',
                     ROOT / 'experiments/partial_ordering/run_study.py',
                     ROOT / 'experiments/community_block_resume.py']
    return sorted(set(source_files() + own + preprocessing))


def source_inventory():
    return {str(path.relative_to(ROOT)): digest(path) for path in sources()}


def verify_inputs(inputs):
    manifest = read(inputs / 'inputs.json')
    if (manifest['upstream_gran'] != UPSTREAM or manifest['split_seed'] != 1234
            or set(manifest['arms']) != set(ORDERS)
            or digest(HERE / 'config.yaml') != manifest['gran_config_sha256']
            or digest(inputs / 'split_audit.json') != manifest['split_audit_sha256']):
        raise ValueError('Input study protocol differs from preparation')
    audit = read(inputs / 'split_audit.json')
    canonical_hash = audit['baseline']['manifest_sha256']
    base_config = yaml.safe_load((inputs / 'bfsdc/config.yaml').read_text())
    del base_config['dataset']['data_path']
    for name, seed in ORDERS.items():
        arm = inputs / name
        cache = arm / 'enzyme'
        record = manifest['arms'][name]
        report = audit['baseline'] if seed is None else audit['arms'][name]
        if (record['ordering_seed'] != seed or digest(arm / 'ordered_graphs.json') != record['ordered_graphs_sha256']
                or digest(arm / 'config.yaml') != record['higen_config_sha256']
                or digest(cache / 'split_manifest.json') != canonical_hash
                or identity(inventory(cache)) != record['cache_sha256']
                or report['cache_inventory_sha256'] != record['cache_sha256']
                or report['counts'] != {'train': 360, 'dev': 89, 'test': 113}
                or report['cross_split']['matches']):
            raise ValueError(f'Stale or invalid prepared input: {arm}')
        if seed is not None and (digest(arm / 'permutations.json') != record['permutation_manifest_sha256']
                                 or report['same_id_isomorphism_checks'] != 562):
            raise ValueError(f'Stale or invalid permutation audit: {arm}')
        config = yaml.safe_load((arm / 'config.yaml').read_text())
        path = config['dataset'].pop('data_path')
        if (Path(path).resolve() != arm or config != base_config or config['train']['is_resume']
                or config['dataset']['is_overwrite_precompute'] or config['model']['is_connected_graph']
                or config['model']['num_canonical_order'] != 1 or config['model']['gen_completion'] != 'NumEdges_None'
                or config['train']['max_epoch'] != EPOCHS[-1] or config['train']['batch_size'] != BATCH_SIZE):
            raise ValueError(f'Unexpected HiGen configuration: {arm}')
    return manifest


def checkpoints(run, epochs):
    return {str(epoch): digest(run / 'checkpoints' / f'model_snapshot_{epoch:07}.pth') for epoch in epochs}


def loaded_order(training, arm):
    record = read(training / 'loaded_graph_order.json')
    expected = read(arm / 'ordered_graphs.json')
    if record['device'] != 'cpu' or set(record['splits']) != set(expected):
        raise ValueError(f'Invalid device or split record: {training}')
    for split, rows in record['splits'].items():
        actual = {str(Path(row['file']).relative_to(arm / 'enzyme')): row['id'] for row in rows}
        if len(rows) != len(actual) or actual != {k: v['id'] for k, v in expected[split].items()}:
            raise ValueError(f'Loaded IDs and files differ from prepared order: {training}')
    return record


def verify_training(run, arm, model, seed, epochs):
    receipt = read(run / 'training.json')
    if (receipt['model'] != model or receipt['training_seed'] != seed
            or receipt['arm'] != str(arm) or receipt['epoch_graph_exposures'] != 360
            or receipt['epochs'] != list(epochs)
            or receipt['checkpoints'] != checkpoints(run, epochs)
            or receipt['loaded_graph_order_sha256'] != digest(run / 'loaded_graph_order.json')
            or receipt['runtime_config_sha256'] != digest(run / 'runtime_config.yaml')):
        raise ValueError(f'Unexpected training receipt: {run}')
    loaded_order(run, arm)
    return receipt


def verify_evaluation(run, training, arm, model, epochs, seeds, count, archive=None):
    audit = read(run / 'audit.json')
    result = read(run / 'results.json')
    validation, test = result['validation'], result['test']
    if (audit['status'] != 'completed' or audit['model'] != model
            or audit['settings']['sample_count'] != count or audit['settings']['kernel'] != 'gaussian_tv'
            or audit['settings']['manifest_sha256'] != digest(arm / 'enzyme/split_manifest.json')
            or audit['ordered_graphs_sha256'] != digest(arm / 'ordered_graphs.json')
            or audit['checkpoint_sha256'] != (archive['checkpoints'] if archive else checkpoints(training, epochs))
            or audit['split_counts'] != {'train': 360, 'dev': 89, 'test': 113}
            or result['epochs'] != list(epochs) or result['seeds'] != list(seeds)
            or set(validation) != set(map(str, epochs)) or set(test) != set(map(str, seeds))):
        raise ValueError(f'Unexpected evaluation receipt: {run}')
    selected = min(epochs, key=lambda epoch: statistics.mean(
        validation[str(epoch)][str(seed)][m] for seed in seeds for m in METRICS))
    if result['selected_epoch'] != selected:
        raise ValueError(f'Validation selection differs: {run}')
    expected = [('validation', epoch, seed) for epoch in epochs for seed in seeds] + [
        ('test', selected, seed) for seed in seeds]
    if [(row['phase'], row['epoch'], row['seed']) for row in audit['runs']] != expected:
        raise ValueError(f'Evaluation is incomplete: {run}')
    for row in audit['runs']:
        epoch, seed = row['epoch'], row['seed']
        is_validation = row['phase'] == 'validation'
        orbit = row['orbit']
        reference_count = 89 if is_validation else 113
        if orbit['failed'] or orbit['attempted'] != count + reference_count or orbit['succeeded'] != orbit['attempted']:
            raise ValueError(f'Invalid ORCA audit: {run}')
        scores = validation[str(epoch)][str(seed)] if is_validation else test[str(seed)]
        if set(scores) != set(METRICS) or not all(map(math.isfinite, scores.values())):
            raise ValueError(f'Invalid MMD scores: {run}')
        if is_validation:
            samples = run / f'epoch_{epoch}_seed_{seed}/graphs.pickle.xz'
            gen = row['generation']
            if (digest(samples) != row['samples_sha256'] or gen['valid_nonempty'] != count
                    or gen['requested'] != count or gen['returned_records'] != count
                    or row.get('archived_sample_sha256') != (archive['sample_sha256'][f'{epoch}:{seed}'] if archive else None)):
                raise ValueError(f'Invalid generated records: {samples}')
    return audit['settings'], result


def stage_command(stage, model, arm, path, seed, smoke, training=None, archive=None):
    command = [sys.executable, '-m', 'experiments.gran_comparison.run_study', stage, model,
               '--arm', str(arm), '--path', str(path), '--seed', str(seed)]
    if smoke:
        command.append('--smoke')
    if training is not None:
        command += ['--training', str(training)]
    if archive is not None:
        command += ['--archive', str(archive)]
    return command


def run_stage(command, log_path, lock):
    with log_path.open('x') as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
                       pass_fds=(lock.fileno(),),
                       env={**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
                            'PYTHONUNBUFFERED': '1'})


def run_pair(output, arm, model, seed, smoke, lock, archive=None):
    epochs, seeds, count = ((1,), (GEN_SEEDS[0],), 3) if smoke else (EPOCHS, GEN_SEEDS, SAMPLE_COUNT)
    output.mkdir(parents=True, exist_ok=True)
    archive_path = None
    if archive:
        training = Path(archive['training'])
        verified = archive
        archive_path = output / 'archived_input.json'
        if archive_path.exists():
            if read(archive_path) != archive:
                raise ValueError(f'Archived input changed: {archive_path}')
        else:
            write_json(archive_path, archive)
        print(f'Reusing trained {model} and saved samples for {arm.name} seed {seed}', flush=True)
    else:
        training = next((path for path in sorted(output.glob('train_*/'), reverse=True)
                         if (path / 'training.json').is_file()), None)
        if training is None:
            training = next_directory(output, 'train')
            print(f'Training {model} {arm.name} seed {seed}. Log: {training.with_suffix(".log")}', flush=True)
            run_stage(stage_command('train', model, arm, training, seed, smoke), training.with_suffix('.log'), lock)
        verified = verify_training(training, arm, model, seed, epochs)
    evaluation = next((path for path in sorted(output.glob('eval_*/'), reverse=True)
                       if (path / 'audit.json').is_file() and read(path / 'audit.json')['status'] == 'completed'), None)
    if evaluation is None:
        evaluation = next_directory(output, 'eval')
        print(f'Evaluating {model} {arm.name} seed {seed}. Log: {evaluation.with_suffix(".log")}', flush=True)
        run_stage(stage_command('evaluate', model, arm, evaluation, seed, smoke, training, archive_path),
                  evaluation.with_suffix('.log'), lock)
    settings, _ = verify_evaluation(evaluation, training, arm, model, epochs, seeds, count, archive)
    receipt = {'training': str(training), 'evaluation': str(evaluation), 'checkpoint_sha256': verified['checkpoints'],
               'audit_sha256': digest(evaluation / 'audit.json'), 'results_sha256': digest(evaluation / 'results.json'),
               'settings': settings}
    path = output / 'completed.json'
    if path.exists():
        if read(path) != receipt:
            raise ValueError(f'Completion record changed: {path}')
    else:
        write_json(path, receipt)
    print(f'Verified {model} {arm.name} seed {seed}', flush=True)


def environment():
    return {'platform': platform.platform(), 'python': sys.version, 'device': 'cpu', 'threads': THREADS,
            'packages': sorted(f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions())}


def frozen_plan(inputs, smoke):
    plan = {'inputs': str(inputs), 'input_sha256': digest(inputs / 'inputs.json'),
            'source_files': source_inventory(), 'environment': environment(), 'smoke': smoke,
            'models': list(MODELS), 'orders': ORDERS,
            'training_seeds': [TRAIN_SEEDS[0]] if smoke else list(TRAIN_SEEDS),
            'generation_seeds': [GEN_SEEDS[0]] if smoke else list(GEN_SEEDS),
            'epoch_candidates': [1] if smoke else list(EPOCHS),
            'samples': 3 if smoke else SAMPLE_COUNT, 'graph_exposures_per_epoch': 360,
            'batch_size': BATCH_SIZE, 'decision': DECISION}
    if not smoke:
        plan['archived_bfsdc'] = archived_baselines(inputs / 'bfsdc', plan['source_files'], plan['environment'])
    return plan


def verify_smoke(inputs, smoke):
    facts = read(smoke / 'diagnostics.json')
    if (facts['plan'] != frozen_plan(inputs, True)
            or digest(smoke / 'targets/targets.json') != facts['target_sha256']):
        raise ValueError('Short diagnostics differ from current inputs, source or runtime')
    targets = read(smoke / 'targets/targets.json')
    if set(targets) != set(ORDERS) - {'bfsdc'} or not all(
            record['gran_targets_changed'] and record['higen_leaf_targets_changed'] for record in targets.values()):
        raise ValueError('Target checks incomplete')
    settings = []
    arm = inputs / SMOKE_ORDER
    for model in MODELS:
        path = smoke / model / SMOKE_ORDER / f'seed_{TRAIN_SEEDS[0]}/completed.json'
        if digest(path) != facts['completion_sha256'][model]:
            raise ValueError(f'Changed smoke result: {path}')
        receipt = read(path)
        training, evaluation = Path(receipt['training']), Path(receipt['evaluation'])
        verify_training(training, arm, model, TRAIN_SEEDS[0], (1,))
        config, _ = verify_evaluation(evaluation, training, arm, model, (1,), (GEN_SEEDS[0],), 3)
        settings.append(config)
    if settings[0] != settings[1]:
        raise ValueError('Smoke runs used different common scoring settings')


def study(args):
    inputs, output, smoke_dir = args.inputs.resolve(), args.output.resolve(), args.smoke_dir.resolve()
    verify_inputs(inputs)
    if args.smoke:
        if args.model or args.order or args.seed:
            raise ValueError('Smoke checks run both models on the first reordered arm')
    else:
        verify_smoke(inputs, smoke_dir)
    plan = frozen_plan(inputs, args.smoke)
    if args.check_only:
        if (output / 'study.json').exists() and read(output / 'study.json') != plan:
            raise ValueError('Study plan differs from saved run')
        total = len(MODELS) * len(ORDERS) * len(TRAIN_SEEDS)
        reused = len(plan.get('archived_bfsdc', {}))
        print(f'Preflight passed. Full matrix: {total - reused} new training runs and {reused} reused HiGen BFSDC runs.')
        return

    output.mkdir(parents=True, exist_ok=True)
    with (output / 'study.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = output / 'study.json'
        if manifest.exists():
            if read(manifest) != plan:
                raise ValueError('Study inputs, code or runtime changed')
        else:
            with ZipFile(output / 'source.zip', 'x', ZIP_DEFLATED) as archive:
                for path in sources():
                    archive.write(path, str(path.relative_to(ROOT)))
            shutil.copyfile(inputs / 'inputs.json', output / 'inputs.json')
            shutil.copyfile(inputs / 'split_audit.json', output / 'split_audit.json')
            (output / 'git-head.txt').write_text(subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True))
            write_json(manifest, plan)

        if args.smoke and not (output / 'targets/targets.json').exists():
            verify_targets(inputs, next_directory(output, 'target_attempt'), TRAIN_SEEDS[0])
            latest = sorted(output.glob('target_attempt_*/targets.json'))[-1]
            (output / 'targets').mkdir(exist_ok=True)
            shutil.copyfile(latest, output / 'targets/targets.json')
        orders = (SMOKE_ORDER,) if args.smoke else ((args.order,) if args.order else ORDERS)
        models = (args.model,) if args.model else MODELS
        training_seeds = (args.seed,) if args.seed else plan['training_seeds']
        for order in orders:
            for seed in training_seeds:
                for model in models:
                    archive = plan.get('archived_bfsdc', {}).get(str(seed)) if model == 'higen' and order == 'bfsdc' else None
                    run_pair(output / model / order / f'seed_{seed}', inputs / order, model, seed, args.smoke, lock, archive)
        if args.smoke and not (output / 'diagnostics.json').exists():
            write_json(output / 'diagnostics.json', {
                'plan': plan, 'target_sha256': digest(output / 'targets/targets.json'),
                'completion_sha256': {model: digest(output / model / SMOKE_ORDER / f'seed_{TRAIN_SEEDS[0]}/completed.json')
                                      for model in MODELS},
            })


def worker(args):
    torch.set_num_threads(THREADS)
    seed_all(args.seed)
    epochs, seeds, count = ((1,), (GEN_SEEDS[0],), 3) if args.smoke else (EPOCHS, GEN_SEEDS, SAMPLE_COUNT)
    arm, path = args.arm.resolve(), args.path.resolve()
    start = time.monotonic()
    if args.stage == 'train':
        path.mkdir(parents=True, exist_ok=False)
        train = {'gran': train_gran, 'higen': train_higen}[args.model]
        train(arm, path, args.seed, epochs[-1], 1 if args.smoke else 200)
        ordered = loaded_order(path, arm)
        write_json(path / 'training.json', {
            'model': args.model, 'training_seed': args.seed, 'arm': str(arm), 'epochs': list(epochs),
            'elapsed_seconds': time.monotonic() - start, 'epoch_graph_exposures': len(ordered['splits']['train']),
            'checkpoints': checkpoints(path, epochs),
            'loaded_graph_order_sha256': digest(path / 'loaded_graph_order.json'),
            'runtime_config_sha256': digest(path / 'runtime_config.yaml'),
        })
    else:
        archive = read(args.archive) if args.archive else None
        evaluate(args.model, args.training.resolve(), arm, path, epochs, seeds, count, archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='stage', required=True)
    batch = subs.add_parser('study')
    batch.add_argument('--inputs', type=Path, default=DEFAULT_INPUTS)
    batch.add_argument('--output', type=Path, required=True)
    batch.add_argument('--smoke-dir', type=Path, default=DEFAULT_SMOKE)
    batch.add_argument('--smoke', action='store_true')
    batch.add_argument('--check-only', action='store_true')
    batch.add_argument('--model', choices=MODELS)
    batch.add_argument('--order', choices=ORDERS)
    batch.add_argument('--seed', type=int, choices=TRAIN_SEEDS)
    for stage in ('train', 'evaluate'):
        command = subs.add_parser(stage)
        command.add_argument('model', choices=MODELS)
        command.add_argument('--arm', type=Path, required=True)
        command.add_argument('--path', type=Path, required=True)
        command.add_argument('--seed', type=int, required=True)
        command.add_argument('--smoke', action='store_true')
        if stage == 'evaluate':
            command.add_argument('--training', type=Path, required=True)
            command.add_argument('--archive', type=Path)
    args = parser.parse_args()
    if args.stage == 'study':
        study(args)
    else:
        worker(args)


if __name__ == '__main__':
    main()
