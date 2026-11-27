"""Safely continue a stopped matched study, restarting unfinished models at epoch 1."""
import datetime
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import platform
import shutil

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from run_record import source_files

SEEDS = (1234, 1235, 1236)
EPOCHS = (400, 600, 800, 1000)
METRICS = ('degree', 'clustering', 'orbit', 'spectral')
ORCHESTRATOR = 'scripts/run_community_block_study.py'


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def process_alive(pid):
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def ensure_stopped(study):
    """Refuse to overlap any original or restarted training/evaluation process."""
    for runtime in list(study.glob('train_*/seed_*/runtime_config.yaml')) + list(study.glob('resume_attempts/**/runtime_config.yaml')):
        config = yaml.safe_load(runtime.read_text())
        if config.get('run_id') and process_alive(config['run_id']):
            raise ValueError(f'Training process {config["run_id"]} may still be running; stop the original study first')
    for config_path in list(study.glob('eval_*/**/config_test_*.yaml')) + list(study.glob('resume_evaluations/**/config_test_*.yaml')):
        config = yaml.safe_load(config_path.read_text())
        if config.get('run_id') and process_alive(config['run_id']):
            raise ValueError(f'Evaluation process {config["run_id"]} may still be running; stop the original study first')


def check_inputs(run_dir, expected_seed, expected_permutation):
    """Verify original source, config, cache and seed provenance before reuse."""
    provenance = run_dir / 'provenance'
    record = json.loads((provenance / 'record.json').read_text())
    if record['seed_roles']['training'] != expected_seed or record['seed_roles']['permutation'] != expected_permutation:
        raise ValueError(f'Seed roles differ from study: {run_dir}')
    if sha256(run_dir / 'input.yaml') != record['input_config_sha256']:
        raise ValueError(f'Input config changed: {run_dir}')
    packages = sorted(f'{d.metadata.get("Name", "unknown")}=={d.version}' for d in importlib.metadata.distributions())
    if (provenance / 'packages.txt').read_text() != '\n'.join(packages) + '\n':
        raise ValueError(f'Python package inventory changed: {run_dir}')
    if record['python'] != sys.version or record['platform'] != platform.platform() or record['gpu_argument'] != -1:
        raise ValueError(f'Python, platform or device selection changed: {run_dir}')
    recorded = record['source_files']
    current = {str(p.relative_to(ROOT)): sha256(p) for p in source_files()}
    for mapping in (recorded, current):
        mapping.pop(ORCHESTRATOR, None)
    if recorded != current:
        raise ValueError(f'Model, training or evaluation source changed since preparation: {run_dir}')
    cache = Path(record['cache_path'])
    inventory = json.loads((provenance / 'cache_inventory.json').read_text())
    actual = {str(p.relative_to(cache)): sha256(p) for p in cache.rglob('*') if p.is_file() and not p.is_symlink()}
    if actual != inventory:
        raise ValueError(f'Cache changed since preparation: {cache}')
    return record


def completed_training(run_dir):
    """Accept only a successfully recorded run with all audited candidate checkpoints."""
    post_path = run_dir / 'provenance/post_run/record.json'
    if not post_path.is_file():
        return False
    post = json.loads(post_path.read_text())
    if post.get('returncode') != 0:
        return False
    models = list((run_dir / 'checkpoints/enzyme').glob('-seed_*'))
    if len(models) != 1:
        return False
    for epoch in EPOCHS:
        checkpoint = models[0] / f'model_snapshot_{epoch:07}.pth'
        if not checkpoint.is_file() or post['checkpoint_sha256'].get(str(checkpoint.resolve())) != sha256(checkpoint):
            return False
    return True


def finished_evaluation(directory):
    """Only a finished, auditable selection and all saved replicates can be reused."""
    result_path, audit_path = directory / 'results.json', directory / 'audit.json'
    if not result_path.is_file() or not audit_path.is_file():
        return False
    try:
        result = json.loads(result_path.read_text())
        audit = json.loads(audit_path.read_text())
        if result['epochs'] != list(EPOCHS) or result['seeds'] != list(SEEDS) or result['selected_epoch'] not in EPOCHS:
            return False
        if len(result['test']) != len(SEEDS) or len(audit['runs']) != len(EPOCHS) * len(SEEDS) + len(SEEDS):
            return False
        for runs in [result['test']] + [result['validation'][str(epoch)] for epoch in EPOCHS]:
            if {run['seed'] for run in runs} != set(SEEDS) or len(runs) != len(SEEDS):
                return False
            if any(not math.isfinite(float(run['scores'][metric])) for run in runs for metric in METRICS):
                return False
        for run in audit['runs']:
            gen = run['generation']
            if gen['returned_records'] != gen['requested'] or gen['empty'] or gen['none_or_missing_leaf'] or run['orbit']['failed']:
                return False
        for epoch in EPOCHS:
            for seed in SEEDS:
                sample = directory / f'epoch_{epoch}_seed_{seed}' / f'gen_graphs_epoch_{epoch:07}.pickle.xz'
                if not sample.is_file():
                    return False
    except (KeyError, TypeError, ValueError, OSError):
        return False
    return True


def next_directory(parent, prefix):
    parent.mkdir(parents=True, exist_ok=True)
    number = 1
    while (parent / f'{prefix}_{number:04}').exists():
        number += 1
    return parent / f'{prefix}_{number:04}'


def run_command(command, log_path):
    with log_path.open('x') as log:
        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, 'OMP_NUM_THREADS': '1', 'PYTHONUNBUFFERED': '1'})
    if result.returncode:
        raise RuntimeError(f'Command failed with exit {result.returncode}; see {log_path}')


def resume_study(study):
    study = Path(study).resolve()
    if not study.is_dir():
        raise ValueError(f'Study directory does not exist: {study}')
    with (study / 'resume.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('Another resume invocation is already running') from None
        return _resume_study(study)


def _resume_study(study):
    study = Path(study).resolve()
    original_state = json.loads((study / 'study.json').read_text())
    if original_state.get('status') == 'completed':
        raise ValueError('The study is already completed')
    if original_state.get('training_seeds') != list(SEEDS) or original_state.get('epochs') != list(EPOCHS) or original_state.get('permutation_seed') != 5678 or original_state.get('generation_seeds') != list(SEEDS):
        raise ValueError('Study manifest differs from the declared protocol')
    ensure_stopped(study)
    configs = {'bfsdc': ROOT / 'configs/higen_Enz_confirmatory_bfsdc.yaml',
               'block': ROOT / 'configs/higen_Enz_confirmatory_block_5678.yaml'}
    # Validate all original prepared records before creating any attempt.
    for arm in configs:
        for seed in SEEDS:
            original = study / f'train_{arm}' / f'seed_{seed}'
            check_inputs(original, seed, 5678 if arm == 'block' else None)
            expected = yaml.safe_load(configs[arm].read_text())
            actual = yaml.safe_load((original / 'input.yaml').read_text())
            for cfg in (expected, actual):
                cfg.pop('seed', None)
                cfg.pop('exp_dir', None)
            if actual != expected:
                raise ValueError(f'Current study config differs from the archived input: {original}')
    attempts = study / 'resume_attempts'
    eval_attempts = study / 'resume_evaluations'
    invocation = next_directory(study / 'resume_history', 'invocation')
    invocation.mkdir(parents=True, exist_ok=False)
    (invocation / 'original_study.json').write_text(json.dumps(original_state, indent=2) + '\n')
    shutil.copyfile(Path(__file__), invocation / 'resume_helper.py')
    shutil.copyfile(ROOT / ORCHESTRATOR, invocation / 'study_launcher.py')
    state = {'status': 'running', 'policy': 'reuse completed models; restart every unfinished model at epoch 1; preserve all partial artifacts',
             'original_study': str(study), 'training': {}, 'evaluation': {}, 'events': [],
             'orchestration_sha256': {'resume_helper.py': sha256(invocation / 'resume_helper.py'),
                                      'study_launcher.py': sha256(invocation / 'study_launcher.py')}}
    state_path = invocation / 'state.json'
    def save():
        state_path.write_text(json.dumps(state, indent=2) + '\n')
    save()
    try:
        for arm in configs:
            for seed in SEEDS:
                label = f'{arm}_{seed}'
                original = study / f'train_{arm}' / f'seed_{seed}'
                candidate = original if completed_training(original) else None
                # A previous resumed invocation may have finished this seed.
                for parent in sorted(attempts.glob(f'{label}_*')) if attempts.exists() else []:
                    run = parent / f'seed_{seed}'
                    if run.is_dir() and completed_training(run):
                        check_inputs(run, seed, 5678 if arm == 'block' else None)
                        candidate = candidate or run
                if candidate is None:
                    dest = next_directory(attempts, label)
                    log = invocation / f'train_{label}.log'
                    command = [sys.executable, str(ROOT / 'scripts/train_seeds.py'), '--config', str(configs[arm]),
                               '--seeds', str(seed), '--gpu', '-1', '--output', str(dest)]
                    if arm == 'block':
                        command += ['--permutation-seed', '5678']
                    event = {'name': f'train_{label}', 'status': 'running', 'command': command, 'log': str(log),
                             'reason': 'unfinished model restarted from epoch 1'}
                    state['events'].append(event)
                    save()
                    print(f'Restarting {label} from epoch 1', flush=True)
                    run_command(command, log)
                    candidate = dest / f'seed_{seed}'
                    if not completed_training(candidate):
                        raise ValueError(f'Training did not produce verified checkpoints: {candidate}')
                    check_inputs(candidate, seed, 5678 if arm == 'block' else None)
                    event['status'] = 'completed'
                else:
                    check_inputs(candidate, seed, 5678 if arm == 'block' else None)
                    print(f'Reusing completed model {label}', flush=True)
                state['training'][label] = str(candidate)
                save()
        first_audit = None
        for arm in configs:
            for seed in SEEDS:
                label = f'{arm}_{seed}'
                original = study / f'eval_{label}'
                candidate = original if finished_evaluation(original) else None
                for path in sorted(eval_attempts.glob(f'{label}_*')) if eval_attempts.exists() else []:
                    provenance = path / 'resume_evaluation_provenance.json'
                    if finished_evaluation(path) and provenance.is_file():
                        previous_run = json.loads(provenance.read_text())
                        model = Path(state['training'][label]) / 'checkpoints/enzyme' / f'-seed_{seed}'
                        hashes = {str(epoch): sha256(model / f'model_snapshot_{epoch:07}.pth') for epoch in EPOCHS}
                        if previous_run.get('training_run') == state['training'][label] and previous_run.get('checkpoint_sha256') == hashes:
                            candidate = candidate or path
                # Original completed evaluations are reusable only if their model is original.
                if candidate == original and state['training'][label] != str(study / f'train_{arm}' / f'seed_{seed}'):
                    candidate = None
                if candidate is not None and first_audit is not None:
                    previous = json.loads(first_audit.read_text())
                    this = json.loads((candidate / 'audit.json').read_text())
                    if previous['settings'] != this['settings'] or previous['split'] != this['split']:
                        raise ValueError(f'Completed evaluation differs from comparison audit: {candidate}')
                if candidate is None:
                    candidate = next_directory(eval_attempts, label)
                    training = Path(state['training'][label])
                    model_dir = training / 'checkpoints/enzyme' / f'-seed_{seed}'
                    command = [sys.executable, str(ROOT / 'scripts/evaluate_checkpoints.py'), '--config', str(training / 'input.yaml'),
                               '--model-dir', str(model_dir), '--epochs', ','.join(map(str, EPOCHS)),
                               '--seeds', ','.join(map(str, SEEDS)), '--output', str(candidate)]
                    if first_audit is not None:
                        command += ['--compare-audit', str(first_audit)]
                    log = invocation / f'eval_{label}.log'
                    event = {'name': f'eval_{label}', 'status': 'running', 'command': command, 'log': str(log)}
                    state['events'].append(event)
                    save()
                    print(f'Evaluating {label}', flush=True)
                    run_command(command, log)
                    if not finished_evaluation(candidate):
                        raise ValueError(f'Evaluation output incomplete: {candidate}')
                    with (candidate / 'resume_evaluation_provenance.json').open('x') as f:
                        json.dump({'training_run': str(training),
                                   'checkpoint_sha256': {str(epoch): sha256(model_dir / f'model_snapshot_{epoch:07}.pth')
                                                         for epoch in EPOCHS}}, f, indent=2)
                    event['status'] = 'completed'
                else:
                    print(f'Reusing completed evaluation {label}', flush=True)
                state['evaluation'][label] = str(candidate)
                first_audit = first_audit or candidate / 'audit.json'
                save()
        summary = {}
        for arm in configs:
            summary[arm] = {}
            for seed in SEEDS:
                results = json.loads((Path(state['evaluation'][f'{arm}_{seed}']) / 'results.json').read_text())
                summary[arm][str(seed)] = {'selected_epoch': results['selected_epoch'],
                    'generation_mean': {m: statistics.mean(x['scores'][m] for x in results['test']) for m in METRICS},
                    'generation_sd': {m: statistics.stdev(x['scores'][m] for x in results['test']) for m in METRICS}}
        date = datetime.date.today().isoformat()
        report = ROOT / 'reports' / f'{date}-community-block-{study.name}-{invocation.name}.md'
        lines = [f'# Exploratory community-block comparison — {date}', '',
                 f'Study `{study}` used fixed hierarchy, split seed 1234, block ordering seed 5678, false connectivity, existing NumEdges_None generator, training and generation seeds 1234–1236, and 1,000 epochs per model. Unfinished models were restarted at epoch 1 with the original seed; completed models were reused. See `{state_path}` and per-run source, cache and checkpoint provenance. The resume orchestration code changed; model, training and evaluation sources were checked against the original snapshots.', '',
                 'For each model select one checkpoint by minimum average validation MMD over degree, clustering, orbit and spectral metrics and all generation seeds, from epochs 400, 600, 800 and 1000. Metrics use gaussian_tv. Individual `results.json`, samples and `audit.json` are in the evaluation paths in the resume state. Failures and counts are recorded in those audits.', '',
                 '| Arm | Training seed | Selected epoch | Degree | Clustering | Orbit | Spectral |', '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
        for arm in configs:
            for seed in SEEDS:
                item = summary[arm][str(seed)]
                lines.append('| ' + ' | '.join([arm, str(seed), str(item['selected_epoch'])] + [f'{item["generation_mean"][m]:.6f}' for m in METRICS]) + ' |')
        lines += ['', 'Each row averages generation replicates for one trained model.', '', '| Metric | BFSDC model mean ± SD | Block model mean ± SD | Paired block − BFSDC | Mean generation SD BFSDC / block |', '| --- | ---: | ---: | ---: | ---: |']
        for metric in METRICS:
            a = [summary['bfsdc'][str(s)]['generation_mean'][metric] for s in SEEDS]
            b = [summary['block'][str(s)]['generation_mean'][metric] for s in SEEDS]
            ga = statistics.mean(summary['bfsdc'][str(s)]['generation_sd'][metric] for s in SEEDS)
            gb = statistics.mean(summary['block'][str(s)]['generation_sd'][metric] for s in SEEDS)
            lines.append(f'| {metric} | {statistics.mean(a):.6f} ± {statistics.stdev(a):.6f} | {statistics.mean(b):.6f} ± {statistics.stdev(b):.6f} | {statistics.mean(y-x for x,y in zip(a,b)):.6f} | {ga:.6f} / {gb:.6f} |')
        lines += ['', 'Generation replicates are not independently trained models. Three training seeds and one ordering seed limit generalization. The generator remains exploratory, can overshoot budgets or hit caps, and its effect on metrics is unknown. The redesigned split is separate from legacy results. No GRAN comparison or causal mechanism is established. See `TODO_NEXT.md` and the split and block diagnostic reports.', '']
        with report.open('x') as f:
            f.write('\n'.join(lines))
        state.update({'summary': summary, 'report': str(report), 'status': 'completed'})
        save()
        original_state.update({'status': 'completed', 'resume_state': str(state_path), 'report': str(report)})
        (study / 'study.json').write_text(json.dumps(original_state, indent=2) + '\n')
        with (ROOT / 'CHANGELOG.md').open('a') as f:
            f.write(f'\n## {date} — Resumed community-block study\n\n- Completed matched BFSDC and block comparisons using completed models and restarted unfinished models; report: `{report.relative_to(ROOT)}`. Source, cache, checkpoint and evaluation audits are in `{state_path}` and the recorded run directories. One ordering seed and exploratory generator limitations remain.\n')
        print('Completed:', state_path, flush=True)
    except BaseException as exc:
        state['status'] = 'failed' if isinstance(exc, Exception) else 'interrupted'
        state['error'] = repr(exc)
        save()
        raise
