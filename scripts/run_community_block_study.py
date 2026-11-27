"""Run the predeclared matched exploratory community-block study sequentially."""
import argparse
import datetime
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [1234, 1235, 1236]
EPOCHS = [400, 600, 800, 1000]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, help='New study directory')
    p.add_argument('--resume', action='store_true', help='Resume an interrupted existing study from saved checkpoints')
    args = p.parse_args()
    output = Path(args.output).resolve()
    if args.resume:
        sys.path.insert(0, str(ROOT))
        from experiments.community_block_resume import resume_study
        try:
            resume_study(output)
        except (ValueError, FileNotFoundError) as exc:
            p.error(str(exc))
        return
    if output.exists():
        p.error('Output already exists; choose a new directory')
    configs = {'bfsdc': ROOT / 'configs/higen_Enz_confirmatory_bfsdc.yaml',
               'block': ROOT / 'configs/higen_Enz_confirmatory_block_5678.yaml'}
    loaded = {k: yaml.safe_load(v.read_text()) for k, v in configs.items()}
    left = json.loads(json.dumps(loaded['bfsdc']))
    right = json.loads(json.dumps(loaded['block']))
    del left['dataset']['data_path'], right['dataset']['data_path']
    if left != right or left['model']['is_connected_graph'] or left['train']['max_epoch'] != 1000 or left['train']['snapshot_epoch'] != 200:
        p.error('Study configs do not match the predeclared protocol')
    output.mkdir(parents=True, exist_ok=False)
    state = {'status': 'running', 'training_seeds': SEEDS, 'permutation_seed': 5678,
             'generation_seeds': SEEDS, 'epochs': EPOCHS, 'runs': [],
             'generator': 'existing NumEdges_None, false connectivity; exploratory'}
    state_path = output / 'study.json'
    def save():
        state_path.write_text(json.dumps(state, indent=2) + '\n')
    def execute(name, command):
        entry = {'name': name, 'command': command, 'status': 'running'}
        state['runs'].append(entry)
        save()
        print(f'Starting {name}', flush=True)
        with (output / f'{name}.log').open('x') as log:
            process = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                     env={**os.environ, 'OMP_NUM_THREADS': '1', 'PYTHONUNBUFFERED': '1'})
        entry['returncode'] = process.returncode
        entry['status'] = 'completed' if process.returncode == 0 else 'failed'
        save()
        if process.returncode:
            raise RuntimeError(f'{name} failed; inspect {output / (name + ".log")}')
        print(f'Completed {name}', flush=True)
    try:
        for arm, cfg in configs.items():
            cmd = [sys.executable, str(ROOT / 'scripts/train_seeds.py'), '--config', str(cfg),
                   '--seeds', ','.join(map(str, SEEDS)), '--gpu', '-1', '--output', str(output / f'train_{arm}')]
            if arm == 'block':
                cmd += ['--permutation-seed', '5678']
            execute(f'train_{arm}', cmd)
        first_audit = None
        for arm in configs:
            for seed in SEEDS:
                run_dir = output / f'train_{arm}' / f'seed_{seed}'
                result_dir = output / f'eval_{arm}_{seed}'
                command = [sys.executable, str(ROOT / 'scripts/evaluate_checkpoints.py'),
                           '--config', str(run_dir / 'input.yaml'),
                           '--model-dir', str(run_dir / 'checkpoints/enzyme' / f'-seed_{seed}'),
                           '--epochs', ','.join(map(str, EPOCHS)), '--seeds', ','.join(map(str, SEEDS)),
                           '--output', str(result_dir)]
                if first_audit is not None:
                    command += ['--compare-audit', str(first_audit)]
                execute(f'eval_{arm}_{seed}', command)
                if first_audit is None:
                    first_audit = result_dir / 'audit.json'
        metrics = ('degree', 'clustering', 'orbit', 'spectral')
        summary = {}
        for arm in configs:
            summary[arm] = {}
            for seed in SEEDS:
                path = output / f'eval_{arm}_{seed}' / 'results.json'
                data = json.loads(path.read_text())
                values = {m: statistics.mean(r['scores'][m] for r in data['test']) for m in metrics}
                summary[arm][str(seed)] = {'selected_epoch': data['selected_epoch'], 'generation_mean': values,
                                           'generation_sd': {m: statistics.stdev(r['scores'][m] for r in data['test']) for m in metrics},
                                           'results_file': str(path)}
        state['summary'] = summary
        date = datetime.date.today().isoformat()
        report = ROOT / 'reports' / f'{date}-community-block-matched.md'
        lines = [f'# Exploratory matched community-block study — {date}', '',
                 'BFSDC and fixed-hierarchy community-block permutation seed 5678 were trained on the topology-grouped seed-1234 split, with false connectivity and the existing exploratory NumEdges_None generator. The same three independently trained seeds 1234–1236, 1,000-epoch budget and generation seeds 1234–1236 were used in both arms. The checkpoint was selected separately for each model by the minimum mean of degree, clustering, orbit and spectral validation MMD across generation seeds, among epochs 400, 600, 800 and 1000. Metrics use gaussian_tv. Generation replicates are not independent models.', '',
                 f'Configurations: `{configs["bfsdc"]}` and `{configs["block"]}`. Study manifest and per-model evaluation results, saved samples, audits and training provenance are under `{output}`. Evaluation rejects invalid graph counts, empty graphs, orbit failures, nonfinite metrics and inconsistent comparison audits. See each `audit.json` and `training.log` for counts and failures.', '',
                 '| Arm | Training seed | Selected epoch | Degree | Clustering | Orbit | Spectral |', '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
        for arm in configs:
            for seed in SEEDS:
                item = summary[arm][str(seed)]
                lines.append('| ' + ' | '.join([arm, str(seed), str(item['selected_epoch'])] + [f'{item["generation_mean"][m]:.6f}' for m in metrics]) + ' |')
        lines += ['', 'Entries average the three generation replicates for each independently trained model.', '',
                  '| Metric | BFSDC model mean ± sample SD | Block model mean ± sample SD | Mean paired block − BFSDC | Mean within-model generation SD, BFSDC / block |',
                  '| --- | ---: | ---: | ---: | ---: |']
        for metric in metrics:
            b = [summary['bfsdc'][str(s)]['generation_mean'][metric] for s in SEEDS]
            a = [summary['block'][str(s)]['generation_mean'][metric] for s in SEEDS]
            gs_b = statistics.mean(summary['bfsdc'][str(s)]['generation_sd'][metric] for s in SEEDS)
            gs_a = statistics.mean(summary['block'][str(s)]['generation_sd'][metric] for s in SEEDS)
            lines.append(f'| {metric} | {statistics.mean(b):.6f} ± {statistics.stdev(b):.6f} | {statistics.mean(a):.6f} ± {statistics.stdev(a):.6f} | {statistics.mean(x-y for x,y in zip(a,b)):.6f} | {gs_b:.6f} / {gs_a:.6f} |')
        lines += ['', 'Three training seeds and one block permutation seed limit uncertainty and ordering generalization. The topology-grouped dataset differs from the legacy 360/89/113 split even though counts match; do not pool the results. The generator can overshoot leaf budgets and exhaust caps, its effects on MMD are unknown, and this study remains exploratory. Matching generation seeds does not ensure identical draws across different models. The tests do not compare HiGen to GRAN or establish causal mechanisms. See `TODO_NEXT.md`, the split and block diagnostic reports, and per-run provenance for remaining work and historical limits.', '']
        with report.open('x') as f:
            f.write('\n'.join(lines))
        state['report'] = str(report)
        state['status'] = 'completed'
        save()
        with (ROOT / 'CHANGELOG.md').open('a') as f:
            f.write(f'\n## {date} — Matched community-block study\n\n- Completed three paired BFSDC and block training runs and validation-selected evaluations; report: `{report.relative_to(ROOT)}`. Generation-seed and independent-model variability are separated there. See `{state_path}` and per-run audits for commands, inputs, scores and failure checks. The exploratory generator, one permutation seed and redesigned-split limitations remain.\n')
        print('Study complete:', state_path, flush=True)
    except BaseException as exc:
        state['status'] = 'failed' if isinstance(exc, Exception) else 'interrupted'
        state['error'] = repr(exc)
        save()
        raise


if __name__ == '__main__':
    main()
