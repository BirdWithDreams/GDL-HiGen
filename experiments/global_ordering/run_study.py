"""Run a matched global-order study after the reference block study completes."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from run_record import source_files

SEEDS = (1234, 1235, 1236)
EPOCHS = (400, 600, 800, 1000)
METRICS = ('degree', 'clustering', 'orbit', 'spectral')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference_path(baseline, kind, seed):
    study = json.loads((baseline / 'study.json').read_text())
    if study.get('resume_state'):
        resumed = json.loads(Path(study['resume_state']).read_text())
        if resumed.get('status') != 'completed':
            raise ValueError('Reference resume state is not completed')
        return Path(resumed[kind][f'bfsdc_{seed}'])
    return baseline / (f'train_bfsdc/seed_{seed}' if kind == 'training' else f'eval_bfsdc_{seed}')


def preflight(baseline, global_cache):
    state_path = baseline / 'study.json'
    if not state_path.is_file() or json.loads(state_path.read_text()).get('status') != 'completed':
        raise ValueError('Reference block study must finish successfully before this study starts')
    perm = json.loads((global_cache / 'permutations.json').read_text())
    if perm['method'] != 'fixed_hierarchy_all_level' or perm['seed'] != 5678:
        raise ValueError('Expected fixed-hierarchy global ordering seed 5678')
    baseline_cache = ROOT / 'data/confirmatory_split/enzyme'
    if digest(baseline_cache / 'split_manifest.json') != perm['source_manifest_sha256']:
        raise ValueError('Baseline split manifest changed after cache preparation')
    recorded = perm['source_files']
    actual_paths = {str(path.relative_to(baseline_cache)) for path in baseline_cache.rglob('*.p')}
    if actual_paths != set(recorded):
        raise ValueError('Baseline source cache file set changed')
    for relative, expected in recorded.items():
        if digest(baseline_cache / relative) != expected:
            raise ValueError(f'Baseline source cache changed: {relative}')
    for relative, expected in perm['preparation_source_sha256'].items():
        if digest(ROOT / relative) != expected or digest(global_cache / 'preparation_source' / relative) != expected:
            raise ValueError(f'Preparation source changed: {relative}')
    audit_path = ROOT / 'results/confirmatory_global_split_audit_20261117.json'
    audit = json.loads(audit_path.read_text())
    arm = audit['arms']['global_5678']
    inventory = {str(p.relative_to(global_cache / 'enzyme')): digest(p)
                 for p in sorted((global_cache / 'enzyme').rglob('*.p'))}
    inventory_hash = hashlib.sha256(json.dumps(inventory, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if inventory_hash != arm['cache_inventory_sha256'] or digest(global_cache / 'permutations.json') != arm['permutation_manifest_sha256']:
        raise ValueError('Global cache or permutation manifest changed since independent audit')
    config = yaml.safe_load((global_cache / 'config.yaml').read_text())
    if config['train']['max_epoch'] != 1000 or config['train']['snapshot_epoch'] != 200 or config['model']['is_connected_graph']:
        raise ValueError('Global training config violates declared protocol')
    current_source = {str(path.relative_to(ROOT)): digest(path) for path in source_files()}
    for seed in SEEDS:
        run = reference_path(baseline, 'training', seed)
        record = json.loads((run / 'provenance/record.json').read_text())
        # The restart support changes only the orchestration script, not model execution.
        original_source = dict(record['source_files'])
        current_model_source = dict(current_source)
        original_source.pop('scripts/run_community_block_study.py', None)
        current_model_source.pop('scripts/run_community_block_study.py', None)
        if original_source != current_model_source:
            raise ValueError(f'Source mismatch with BFSDC training seed {seed}; prepare matched baseline again')
        prior = yaml.safe_load((run / 'input.yaml').read_text())
        this = json.loads(json.dumps(config))
        for item in (prior, this):
            item.pop('exp_dir', None)
            item.pop('seed', None)
            item['dataset'].pop('data_path', None)
        if prior != this:
            raise ValueError(f'Training configuration differs from BFSDC seed {seed}')
        post = json.loads((run / 'provenance/post_run/record.json').read_text())
        for epoch in EPOCHS:
            checkpoint = run / 'checkpoints/enzyme' / f'-seed_{seed}' / f'model_snapshot_{epoch:07}.pth'
            if post['checkpoint_sha256'].get(str(checkpoint.resolve())) != digest(checkpoint):
                raise ValueError(f'Baseline checkpoint hash mismatch: {checkpoint}')
        for filename in ('results.json', 'audit.json'):
            if not (reference_path(baseline, 'evaluation', seed) / filename).is_file():
                raise ValueError(f'Missing reference evaluation {seed}: {filename}')
    return config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-study', default='exp/community_block_study_20261117')
    p.add_argument('--global-cache', default='data/confirmatory_global_5678')
    p.add_argument('--output', required=True)
    p.add_argument('--check-only', action='store_true', help='Check prerequisites without starting training')
    p.add_argument('--resume', action='store_true', help='Continue a stopped study, restarting unfinished models from epoch 1')
    args = p.parse_args()
    baseline = Path(args.baseline_study).resolve()
    cache = Path(args.global_cache).resolve()
    output = Path(args.output).resolve()
    if output.exists() and not args.resume:
        p.error('Output already exists; choose a new directory')
    if args.resume and not output.is_dir():
        p.error('Resume requires an existing study directory')
    try:
        preflight(baseline, cache)
    except (OSError, ValueError, KeyError) as exc:
        p.error(str(exc))
    if args.resume:
        sys.path.insert(0, str(ROOT))
        from experiments.global_ordering.resume_study import resume_study
        try:
            resume_study(output, baseline, cache, check_only=args.check_only)
        except (OSError, ValueError, KeyError) as exc:
            p.error(str(exc))
        return
    if args.check_only:
        print('All global-study prerequisites passed.')
        return
    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(cache / 'preparation_source', output / 'preparation_source')
    shutil.copyfile(cache / 'permutations.json', output / 'permutations.json')
    shutil.copyfile(Path(__file__), output / 'run_study.py')
    shutil.copyfile(cache / 'config.yaml', output / 'global_input_config.yaml')
    state = {'status': 'running', 'reference_study': str(baseline), 'global_cache': str(cache),
             'seeds': {'split': 1234, 'training': SEEDS, 'permutation': 5678, 'generation': SEEDS},
             'epochs': EPOCHS, 'runs': []}
    state_path = output / 'study.json'
    def save():
        state_path.write_text(json.dumps(state, indent=2) + '\n')
    def run(name, command):
        record = {'name': name, 'command': command, 'status': 'running'}
        state['runs'].append(record)
        save()
        print('Starting', name, flush=True)
        with (output / f'{name}.log').open('x') as log:
            proc = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                  env={**os.environ, 'OMP_NUM_THREADS': '1', 'PYTHONUNBUFFERED': '1'})
        record.update({'returncode': proc.returncode, 'status': 'completed' if not proc.returncode else 'failed'})
        save()
        if proc.returncode:
            raise RuntimeError(f'{name} failed; see {output / (name + ".log")}')
        print('Completed', name, flush=True)
    try:
        run('train_global', [sys.executable, str(ROOT / 'scripts/train_seeds.py'), '--config', str(cache / 'config.yaml'),
                             '--seeds', ','.join(map(str, SEEDS)), '--permutation-seed', '5678', '--gpu', '-1',
                             '--output', str(output / 'train_global')])
        for seed in SEEDS:
            train = output / 'train_global' / f'seed_{seed}'
            run(f'eval_global_{seed}', [sys.executable, str(ROOT / 'scripts/evaluate_checkpoints.py'),
                '--config', str(train / 'input.yaml'), '--model-dir', str(train / 'checkpoints/enzyme' / f'-seed_{seed}'),
                '--epochs', ','.join(map(str, EPOCHS)), '--seeds', ','.join(map(str, SEEDS)),
                '--output', str(output / f'eval_global_{seed}'),
                '--compare-audit', str(reference_path(baseline, 'evaluation', seed) / 'audit.json')])
        details = {}
        for arm in ('bfsdc', 'global'):
            details[arm] = {}
            for seed in SEEDS:
                directory = reference_path(baseline, 'evaluation', seed) if arm == 'bfsdc' else output / f'eval_global_{seed}'
                data = json.loads((directory / 'results.json').read_text())
                details[arm][str(seed)] = {'selected_epoch': data['selected_epoch'], 'results_file': str(directory / 'results.json'),
                    'generation_mean': {m: statistics.mean(x['scores'][m] for x in data['test']) for m in METRICS},
                    'generation_sd': {m: statistics.stdev(x['scores'][m] for x in data['test']) for m in METRICS}}
        date = datetime.date.today().isoformat()
        report_path = ROOT / 'reports' / f'{date}-global-ordering-{output.name}.md'
        lines = [f'# Exploratory global-order comparison — {date}', '',
                 f'BFSDC reference `{baseline}` and fixed-hierarchy all-level ordering seed 5678 `{output}` use the topology-grouped split seed 1234, false connectivity, existing exploratory NumEdges_None generator, training seeds 1234–1236, 1,000 epochs, checkpoint candidates 400/600/800/1000, and generation seeds 1234–1236. Each model uses the minimum average of four validation MMDs across generation seeds for checkpoint selection. Structural MMD uses gaussian_tv. Evaluation checks matching settings and split audit, graph counts, ORCA failures and finite scores; inspect each saved audit and sample for details.', '',
                 '| Arm | Training seed | Selected epoch | Degree | Clustering | Orbit | Spectral |', '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
        for arm in details:
            for seed in SEEDS:
                entry = details[arm][str(seed)]
                lines.append('| ' + ' | '.join([arm, str(seed), str(entry['selected_epoch'])] + [f'{entry["generation_mean"][m]:.6f}' for m in METRICS]) + ' |')
        lines += ['', 'Each value averages three generation replicates from one trained model.', '',
                  '| Metric | BFSDC model mean ± SD | Global model mean ± SD | Mean paired global − BFSDC | Mean generation SD, BFSDC / global |',
                  '| --- | ---: | ---: | ---: | ---: |']
        for metric in METRICS:
            a = [details['bfsdc'][str(s)]['generation_mean'][metric] for s in SEEDS]
            b = [details['global'][str(s)]['generation_mean'][metric] for s in SEEDS]
            ga = statistics.mean(details['bfsdc'][str(s)]['generation_sd'][metric] for s in SEEDS)
            gb = statistics.mean(details['global'][str(s)]['generation_sd'][metric] for s in SEEDS)
            lines.append(f'| {metric} | {statistics.mean(a):.6f} ± {statistics.stdev(a):.6f} | {statistics.mean(b):.6f} ± {statistics.stdev(b):.6f} | {statistics.mean(y-x for x,y in zip(a,b)):.6f} | {ga:.6f} / {gb:.6f} |')
        lines += ['', 'Table 12 reports HiGen random-order ENZYMES degree, clustering, orbit and spectral values 0.00331, 0.0234, 0.00206 and 0.00910. These published values are descriptive, not a matched comparison: the paper does not specify the randomization algorithm or fixed-hierarchy policy, and dataset, split, generator and checkpoint procedures are not established as identical. The local study uses one fixed permutation seed and three independently trained models; matching generation seeds does not ensure paired draws. It does not measure GRAN or establish causal mechanisms. The legacy split and prior results remain separate. See `TODO_NEXT.md` and the global-ordering diagnostic report for remaining limitations.', '']
        with report_path.open('x') as f:
            f.write('\n'.join(lines))
        state.update({'summary': details, 'report': str(report_path), 'status': 'completed'})
        save()
        with (ROOT / 'CHANGELOG.md').open('a') as f:
            f.write(f'\n## {date} — Global-order matched study\n\n- Completed and evaluated three fixed-hierarchy global-order models against matched BFSDC references; see `{report_path.relative_to(ROOT)}` and per-run audits. Generation and independent-model variability are reported separately; one permutation seed and exploratory generator limitations remain.\n')
        print('Study complete:', state_path, flush=True)
    except BaseException as exc:
        state.update({'status': 'failed' if isinstance(exc, Exception) else 'interrupted', 'error': repr(exc)})
        save()
        raise


if __name__ == '__main__':
    main()
