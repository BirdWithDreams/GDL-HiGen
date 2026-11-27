"""Resume global-ordering study by restarting unfinished models from epoch 1."""
import datetime
import fcntl
import json
from pathlib import Path
import shutil
import statistics
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.community_block_resume import (
    check_inputs, completed_training, ensure_stopped, finished_evaluation,
    next_directory, run_command, sha256,
)
from experiments.global_ordering.run_study import EPOCHS, METRICS, SEEDS, reference_path


def _same_config(run, archived):
    actual = yaml.safe_load((run / 'input.yaml').read_text())
    expected = yaml.safe_load(archived.read_text())
    for item in (actual, expected):
        item.pop('seed', None)
        item.pop('exp_dir', None)
    return actual == expected


def _check_run(run, seed, archived):
    check_inputs(run, seed, 5678)
    if not _same_config(run, archived):
        raise ValueError(f'Global run configuration differs from archived input: {run}')


def _evaluation_matches(directory, baseline, training, seed, resumed):
    if not finished_evaluation(directory):
        return False
    if resumed:
        provenance = directory / 'resume_evaluation_provenance.json'
        if not provenance.is_file():
            return False
        metadata = json.loads(provenance.read_text())
        model = training / 'checkpoints/enzyme' / f'-seed_{seed}'
        hashes = {str(epoch): sha256(model / f'model_snapshot_{epoch:07}.pth') for epoch in EPOCHS}
        if metadata.get('training_run') != str(training) or metadata.get('checkpoint_sha256') != hashes:
            return False
    previous = json.loads((reference_path(baseline, 'evaluation', seed) / 'audit.json').read_text())
    current = json.loads((directory / 'audit.json').read_text())
    if previous['settings'] != current['settings'] or previous['split'] != current['split']:
        raise ValueError(f'Completed evaluation differs from BFSDC reference audit: {directory}')
    return True


def _verify_study(study, baseline, cache):
    state = json.loads((study / 'study.json').read_text())
    if state.get('status') == 'completed':
        raise ValueError('The global-ordering study is already completed')
    expected_seeds = {'split': 1234, 'training': list(SEEDS), 'permutation': 5678, 'generation': list(SEEDS)}
    if state.get('seeds') != expected_seeds or state.get('epochs') != list(EPOCHS):
        raise ValueError('Study seed roles or checkpoint candidates differ from the protocol')
    if Path(state['reference_study']).resolve() != baseline or Path(state['global_cache']).resolve() != cache:
        raise ValueError('Study reference or global cache differs from the original invocation')
    if sha256(study / 'global_input_config.yaml') != sha256(cache / 'config.yaml'):
        raise ValueError('Global configuration changed since the original study')
    if sha256(study / 'permutations.json') != sha256(cache / 'permutations.json'):
        raise ValueError('Global permutation manifest changed since the original study')
    for path in (cache / 'preparation_source').rglob('*'):
        if path.is_file():
            archived = study / 'preparation_source' / path.relative_to(cache / 'preparation_source')
            if not archived.is_file() or sha256(archived) != sha256(path):
                raise ValueError(f'Archived preparation source changed: {archived}')
    ensure_stopped(study)
    return state


def resume_study(study, baseline, cache, check_only=False):
    study, baseline, cache = (Path(p).resolve() for p in (study, baseline, cache))
    with (study / 'resume.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('Another resume invocation is already running') from None
        original_state = _verify_study(study, baseline, cache)
        archived = study / 'global_input_config.yaml'
        # Validate any original records that were fully written before interruption.
        for seed in SEEDS:
            original = study / 'train_global' / f'seed_{seed}'
            if (original / 'provenance/record.json').is_file():
                _check_run(original, seed, archived)
        if check_only:
            print('Global study restart checks passed. No training or evaluation was run.')
            return
        invocation = next_directory(study / 'resume_history', 'invocation')
        invocation.mkdir(parents=True, exist_ok=False)
        (invocation / 'original_study.json').write_text(json.dumps(original_state, indent=2) + '\n')
        shutil.copyfile(Path(__file__), invocation / 'resume_helper.py')
        shutil.copyfile(ROOT / 'experiments/global_ordering/run_study.py', invocation / 'study_launcher.py')
        state = {'status': 'running', 'policy': 'reuse verified completed work; restart unfinished models at epoch 1',
                 'reference_study': str(baseline), 'global_cache': str(cache), 'training': {}, 'evaluation': {},
                 'events': [], 'orchestration_sha256': {'resume_helper.py': sha256(invocation / 'resume_helper.py'),
                                                       'study_launcher.py': sha256(invocation / 'study_launcher.py')}}
        state_path = invocation / 'state.json'
        def save():
            state_path.write_text(json.dumps(state, indent=2) + '\n')
        save()
        try:
            attempts = study / 'resume_attempts'
            for seed in SEEDS:
                label = f'global_{seed}'
                original = study / 'train_global' / f'seed_{seed}'
                candidate = original if completed_training(original) else None
                for path in sorted(attempts.glob(f'{label}_*')) if attempts.exists() else []:
                    run = path / f'seed_{seed}'
                    if run.is_dir() and completed_training(run):
                        _check_run(run, seed, archived)
                        candidate = candidate or run
                if candidate is None:
                    destination = next_directory(attempts, label)
                    log = invocation / f'train_{label}.log'
                    command = [sys.executable, str(ROOT / 'scripts/train_seeds.py'), '--config', str(cache / 'config.yaml'),
                               '--seeds', str(seed), '--permutation-seed', '5678', '--gpu', '-1', '--output', str(destination)]
                    event = {'name': f'train_{label}', 'status': 'running', 'command': command,
                             'log': str(log), 'reason': 'unfinished model restarted from epoch 1'}
                    state['events'].append(event)
                    save()
                    print(f'Restarting {label} from epoch 1', flush=True)
                    run_command(command, log)
                    candidate = destination / f'seed_{seed}'
                    if not completed_training(candidate):
                        raise ValueError(f'Training did not produce verified checkpoints: {candidate}')
                    _check_run(candidate, seed, archived)
                    event['status'] = 'completed'
                else:
                    _check_run(candidate, seed, archived)
                    print(f'Reusing completed model {label}', flush=True)
                state['training'][label] = str(candidate)
                save()
            eval_attempts = study / 'resume_evaluations'
            for seed in SEEDS:
                label = f'global_{seed}'
                training = Path(state['training'][label])
                original = study / f'eval_{label}'
                candidate = None
                if training == study / 'train_global' / f'seed_{seed}' and _evaluation_matches(original, baseline, training, seed, resumed=False):
                    candidate = original
                for path in sorted(eval_attempts.glob(f'{label}_*')) if eval_attempts.exists() else []:
                    if _evaluation_matches(path, baseline, training, seed, resumed=True):
                        candidate = candidate or path
                if candidate is None:
                    candidate = next_directory(eval_attempts, label)
                    model = training / 'checkpoints/enzyme' / f'-seed_{seed}'
                    log = invocation / f'eval_{label}.log'
                    command = [sys.executable, str(ROOT / 'scripts/evaluate_checkpoints.py'), '--config', str(training / 'input.yaml'),
                               '--model-dir', str(model), '--epochs', ','.join(map(str, EPOCHS)),
                               '--seeds', ','.join(map(str, SEEDS)), '--output', str(candidate),
                               '--compare-audit', str(reference_path(baseline, 'evaluation', seed) / 'audit.json')]
                    event = {'name': f'eval_{label}', 'status': 'running', 'command': command, 'log': str(log)}
                    state['events'].append(event)
                    save()
                    print(f'Evaluating {label}', flush=True)
                    run_command(command, log)
                    if not _evaluation_matches(candidate, baseline, training, seed, resumed=False):
                        raise ValueError(f'Evaluation output incomplete: {candidate}')
                    with (candidate / 'resume_evaluation_provenance.json').open('x') as f:
                        json.dump({'training_run': str(training),
                                   'checkpoint_sha256': {str(e): sha256(model / f'model_snapshot_{e:07}.pth') for e in EPOCHS}}, f, indent=2)
                    event['status'] = 'completed'
                else:
                    print(f'Reusing completed evaluation {label}', flush=True)
                state['evaluation'][label] = str(candidate)
                save()
            details = {}
            for arm in ('bfsdc', 'global'):
                details[arm] = {}
                for seed in SEEDS:
                    directory = reference_path(baseline, 'evaluation', seed) if arm == 'bfsdc' else Path(state['evaluation'][f'global_{seed}'])
                    data = json.loads((directory / 'results.json').read_text())
                    details[arm][str(seed)] = {'selected_epoch': data['selected_epoch'], 'results_file': str(directory / 'results.json'),
                        'generation_mean': {m: statistics.mean(x['scores'][m] for x in data['test']) for m in METRICS},
                        'generation_sd': {m: statistics.stdev(x['scores'][m] for x in data['test']) for m in METRICS}}
            date = datetime.date.today().isoformat()
            report_path = ROOT / 'reports' / f'{date}-global-ordering-{study.name}-{invocation.name}.md'
            lines = [f'# Exploratory global-order comparison — {date}', '',
                     f'BFSDC reference `{baseline}` and fixed-hierarchy global ordering seed 5678 `{study}` use split seed 1234, training and generation seeds 1234–1236, 1,000 epochs, false connectivity, and the exploratory existing NumEdges_None generator. Unfinished models were restarted from epoch 1 with their original seeds; partial artifacts were preserved. See `{state_path}` for training, evaluation and provenance paths.', '',
                     'Each model selects one checkpoint among epochs 400, 600, 800 and 1000 by minimum average validation MMD over degree, clustering, orbit and spectral metrics and all generation seeds. Metrics use gaussian_tv. Individual results, saved samples and audits are in the recorded evaluation paths.', '',
                     '| Arm | Training seed | Selected epoch | Degree | Clustering | Orbit | Spectral |', '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
            for arm in details:
                for seed in SEEDS:
                    item = details[arm][str(seed)]
                    lines.append('| ' + ' | '.join([arm, str(seed), str(item['selected_epoch'])] + [f'{item["generation_mean"][m]:.6f}' for m in METRICS]) + ' |')
            lines += ['', 'Each row averages three generation replicates from one independently trained model.', '',
                      '| Metric | BFSDC model mean ± SD | Global model mean ± SD | Paired global − BFSDC | Mean generation SD BFSDC / global |',
                      '| --- | ---: | ---: | ---: | ---: |']
            for metric in METRICS:
                a = [details['bfsdc'][str(s)]['generation_mean'][metric] for s in SEEDS]
                b = [details['global'][str(s)]['generation_mean'][metric] for s in SEEDS]
                ga = statistics.mean(details['bfsdc'][str(s)]['generation_sd'][metric] for s in SEEDS)
                gb = statistics.mean(details['global'][str(s)]['generation_sd'][metric] for s in SEEDS)
                lines.append(f'| {metric} | {statistics.mean(a):.6f} ± {statistics.stdev(a):.6f} | {statistics.mean(b):.6f} ± {statistics.stdev(b):.6f} | {statistics.mean(y-x for x,y in zip(a,b)):.6f} | {ga:.6f} / {gb:.6f} |')
            lines += ['', 'Table 12 reports HiGen random-order ENZYMES degree, clustering, orbit and spectral values 0.00331, 0.0234, 0.00206 and 0.00910. These are contextual, not matched: the paper does not establish the randomization, hierarchy, dataset, split, generator or checkpoint-selection procedure used here. Three models and one ordering seed limit generalization; generation replicates are not independent models. The generator can exceed budgets or hit caps. This is not a GRAN comparison and does not establish causation. See TODO_NEXT.md and the global-order diagnostic for limitations.', '']
            with report_path.open('x') as f:
                f.write('\n'.join(lines))
            state.update({'summary': details, 'report': str(report_path), 'status': 'completed'})
            save()
            original_state.update({'status': 'completed', 'resume_state': str(state_path), 'report': str(report_path)})
            (study / 'study.json').write_text(json.dumps(original_state, indent=2) + '\n')
            with (ROOT / 'CHANGELOG.md').open('a') as f:
                f.write(f'\n## {date} — Restarted global-order study\n\n- Completed the matched global-order study using verified completed models and restarting unfinished models from epoch 1; report: `{report_path.relative_to(ROOT)}`. Inputs, audits and attempts are in `{state_path}`. One ordering seed and exploratory generator limitations remain.\n')
            print('Completed:', state_path, flush=True)
        except BaseException as exc:
            state.update({'status': 'failed' if isinstance(exc, Exception) else 'interrupted', 'error': repr(exc)})
            save()
            raise
