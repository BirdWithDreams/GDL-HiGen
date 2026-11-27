"""Analyze a complete matched HiGen–GRAN study from its saved artifacts."""
import argparse
import hashlib
from pathlib import Path
import statistics
from zipfile import ZipFile

import numpy as np

from experiments.gran_comparison.archived import archived_baselines
from experiments.gran_comparison.inputs import (
    DECISION, EPOCHS, GEN_SEEDS, METRICS, ORDERS, ORDER_SEEDS, SAMPLE_COUNT, TRAIN_SEEDS, digest, write_json,
)
from experiments.gran_comparison.run_study import MODELS, read, verify_evaluation, verify_inputs, verify_training


def classify(lower, upper, threshold):
    if upper < -threshold:
        return 'supports lower HiGen sensitivity'
    if lower > threshold:
        return 'supports lower GRAN sensitivity'
    return 'inconclusive'


def summarize(cells):
    """Resample complete training-seed rows and ordering-seed columns independently."""
    count = DECISION['bootstrap_draws']
    rng = np.random.default_rng(DECISION['bootstrap_seed'])
    train_draws = rng.integers(len(TRAIN_SEEDS), size=(count, len(TRAIN_SEEDS), 1))
    order_draws = rng.integers(len(ORDER_SEEDS), size=(count, 1, len(ORDER_SEEDS)))
    comparisons = {}
    outcomes = []
    for metric in METRICS:
        matrix = np.zeros((len(TRAIN_SEEDS), len(ORDER_SEEDS)))
        baseline = {}
        shifts = {model: {} for model in MODELS}
        for i, seed in enumerate(TRAIN_SEEDS):
            baseline[seed] = {model: cells[model]['bfsdc'][seed]['test_mean'][metric] for model in MODELS}
            for j, permutation in enumerate(ORDER_SEEDS):
                label = f'order_{permutation}'
                signed = {model: cells[model][label][seed]['test_mean'][metric] - baseline[seed][model] for model in MODELS}
                matrix[i, j] = abs(signed['higen']) - abs(signed['gran'])
                for model in MODELS:
                    shifts[model].setdefault(seed, {})[permutation] = signed[model]
        boot = matrix[train_draws, order_draws].mean(axis=(1, 2))
        lower, upper = np.percentile(boot, DECISION['percentiles']).tolist()
        status = classify(lower, upper, DECISION['material_mmd'])
        outcomes.append(status)
        comparisons[metric] = {
            'mean_difference_in_absolute_change': float(matrix.mean()),
            'descriptive_bootstrap_range': [lower, upper], 'finding': status,
            'mean_by_training_seed': dict(zip(TRAIN_SEEDS, matrix.mean(axis=1).tolist())),
            'mean_by_ordering_seed': dict(zip(ORDER_SEEDS, matrix.mean(axis=0).tolist())),
            'paired_differences': {seed: dict(zip(ORDER_SEEDS, row.tolist()))
                                   for seed, row in zip(TRAIN_SEEDS, matrix)},
            'signed_shifts': shifts,
            'models': {
                model: {
                    'mean_absolute_change': statistics.mean(abs(x) for row in shifts[model].values() for x in row.values()),
                    'mean_signed_change': statistics.mean(x for row in shifts[model].values() for x in row.values()),
                } for model in MODELS
            },
        }
    if all(x == outcomes[0] for x in outcomes):
        finding = outcomes[0]
    else:
        finding = 'mixed across metrics'
    return {'decision': DECISION, 'finding': finding, 'metrics': comparisons}


def collect(study):
    plan = read(study / 'study.json')
    if (plan['smoke'] or plan['models'] != list(MODELS) or plan['orders'] != ORDERS
            or plan['training_seeds'] != list(TRAIN_SEEDS) or plan['generation_seeds'] != list(GEN_SEEDS)
            or plan['epoch_candidates'] != list(EPOCHS) or plan['samples'] != SAMPLE_COUNT
            or plan['decision'] != DECISION):
        raise ValueError('Expected the complete preregistered study')
    inputs = Path(plan['inputs'])
    verify_inputs(inputs)
    if digest(inputs / 'inputs.json') != plan['input_sha256']:
        raise ValueError('Study inputs have changed')
    with ZipFile(study / 'source.zip') as archive:
        actual = {member: hashlib.sha256(archive.read(member)).hexdigest() for member in archive.namelist()}
        if actual != plan['source_files']:
            raise ValueError('Archived source differs from the study plan')
    baselines = archived_baselines(inputs / 'bfsdc', plan['source_files'], plan['environment'])
    if plan['archived_bfsdc'] != baselines:
        raise ValueError('Archived BFSDC inputs changed since the study was initialized')
    settings = None
    cells = {model: {name: {} for name in ORDERS} for model in MODELS}
    for order in ORDERS:
        for seed in TRAIN_SEEDS:
            for model in MODELS:
                item = read(study / model / order / f'seed_{seed}/completed.json')
                training, evaluation = Path(item['training']), Path(item['evaluation'])
                archive = baselines[str(seed)] if model == 'higen' and order == 'bfsdc' else None
                if archive and training != Path(archive['training']):
                    raise ValueError(f'Unexpected archived training run: {training}')
                train_receipt = archive or verify_training(training, inputs / order, model, seed, EPOCHS)
                checked, result = verify_evaluation(evaluation, training, inputs / order, model, EPOCHS,
                                                     GEN_SEEDS, SAMPLE_COUNT, archive)
                if (checked != item['settings'] or (settings is not None and checked != settings)
                        or item['checkpoint_sha256'] != train_receipt['checkpoints']
                        or digest(evaluation / 'audit.json') != item['audit_sha256']
                        or digest(evaluation / 'results.json') != item['results_sha256']):
                    raise ValueError(f'Changed evaluation or mismatched settings: {evaluation}')
                settings = checked
                scores = {m: [result['test'][str(s)][m] for s in GEN_SEEDS] for m in METRICS}
                audit = read(evaluation / 'audit.json')
                native = [row['native'] for row in audit['runs'] if row['phase'] == 'validation']
                cells[model][order][seed] = {
                    'training': str(training), 'evaluation': str(evaluation),
                    'elapsed_training_seconds': train_receipt.get('elapsed_seconds'),
                    'training_platform': archive['training_platform'] if archive else plan['environment']['platform'],
                    'reused_training_and_samples': archive is not None,
                    'selected_epoch': result['selected_epoch'],
                    'test_mean': {m: statistics.mean(values) for m, values in scores.items()},
                    'generation_sd': {m: statistics.stdev(values) for m, values in scores.items()},
                    'validation_generations': len(native),
                    'test_scoring_passes': len(GEN_SEEDS),
                    'native_self_loops_removed': sum(row['self_loops_removed'] for row in native),
                    'native_generated_node_range': [min(n for row in native for n in row['node_counts']),
                                                    max(n for row in native for n in row['node_counts'])],
                    'native_graphs_with_isolates': sum(c > 0 for row in native for c in row['isolate_counts']),
                }
    return plan, cells


def report(path, study, plan, cells, comparison, result_file):
    lines = ['# Matched HiGen–GRAN ordering sensitivity', '',
             f'Overall finding for the tested settings: **{comparison["finding"]}**.', '',
             '| Metric | HiGen mean absolute MMD shift | GRAN mean absolute MMD shift | HiGen − GRAN | Descriptive 95% range | Finding |',
             '| --- | ---: | ---: | ---: | --- | --- |']
    for metric, row in comparison['metrics'].items():
        higen, gran = [row['models'][model]['mean_absolute_change'] for model in MODELS]
        low, high = row['descriptive_bootstrap_range']
        lines.append(f'| {metric} | {higen:.6f} | {gran:.6f} | {row["mean_difference_in_absolute_change"]:+.6f} '
                     f'| {low:+.6f} to {high:+.6f} | {row["finding"]} |')
    lines += ['', 'An absolute shift measures how far MMD moved from each model’s own BFSDC baseline. A negative '
              'HiGen − GRAN difference favors lower HiGen sensitivity. Resampling the training and ordering seed '
              'labels independently preserves the pairing and reuse of each BFSDC run. The percentile range is '
              'descriptive with three seeds on each dimension. A metric supports one model if its entire range '
              'exceeds 0.005 MMD in that direction. Overall agreement requires the four metric classifications '
              'to agree.', '', '## Absolute scores and generation variation', '',
              'Rows report means over independently trained models after averaging generation replicates. Each '
              'parenthetical value is the mean within-model generation SD.', '',
              '| Model | Order | Degree | Clustering | Orbit | Spectral |',
              '| --- | --- | ---: | ---: | ---: | ---: |']
    for model in MODELS:
        for order, trained in cells[model].items():
            entries = []
            for m in METRICS:
                mean = statistics.mean(v['test_mean'][m] for v in trained.values())
                sd = statistics.mean(v['generation_sd'][m] for v in trained.values())
                entries.append(f'{mean:.6f} ({sd:.6f})')
            lines.append('| ' + ' | '.join([model, order, *entries]) + ' |')
    lines += ['', '## Signed changes', '', 'Negative shifts indicate lower MMD than BFSDC. Each value averages '
              'the nine matched training-seed and ordering-seed cells.', '',
              '| Metric | HiGen mean signed shift | GRAN mean signed shift |',
              '| --- | ---: | ---: |']
    for metric, row in comparison['metrics'].items():
        higen, gran = [row['models'][model]['mean_signed_change'] for model in MODELS]
        lines.append(f'| {metric} | {higen:+.6f} | {gran:+.6f} |')
    lines += ['', '## Inputs, audits and limits', '',
              f'Study receipts and archived source are in `{study}`. The full paired matrix, signed shifts '
              f'for each seed pair, selected epochs, run paths and generation SDs are in `{result_file}`. '
              f'Prepared graph inventories and split audit are in `{plan["inputs"]}`.', '',
              'Both models used the topology-grouped 360/89/113 split (seed 1234) and matched leaf sequences. '
              'Fixed order seeds were 6578–6580. Training and generation seeds were 1234–1236. Each model had '
              '1,000 training epochs with batch size 8 and 112 graphs per generation replicate. Candidates were '
              'epochs 400, 600, 800 and 1000. Selection minimized mean validation MMD across four metrics and '
              'three generation seeds. Scoring used the shared gaussian_tv evaluator.', '',
              f'New runs used `{plan["environment"]["platform"]}` on CPU. The three HiGen BFSDC models and '
              'samples were reused and rescored with the common evaluator. The archived training platforms are '
              'recorded per model. An OS version match was waived for reuse. All checkpoint hashes, '
              'loader IDs and file paths, validation selections, sample hashes, graph counts and ORCA audits '
              'were checked. Models retained their own generation mechanisms. GRAN samples its node count from '
              'the training distribution and retains sampled isolates during shared conversion. HiGen uses the '
              'existing exploratory NumEdges_None generator. Per-model output summaries and training times '
              'are recorded in the result file. This compares the fitted single-order systems on one dataset '
              'and a fixed-hierarchy perturbation. A hierarchy ablation would be needed to isolate a causal '
              'effect. See section 7 of TODO_NEXT.md before moving to augmentation.', '']
    with path.open('x') as stream:
        stream.write('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists() or args.output.exists():
        parser.error('Use new paths for reports and results')
    study = args.study.resolve()
    plan, cells = collect(study)
    comparison = summarize(cells)
    args.output.mkdir(parents=True)
    path = args.output / 'comparison.json'
    write_json(path, {'models': cells, **comparison})
    report(args.report, study, plan, cells, comparison, path)
    print(f'Wrote {args.report} and {path}', flush=True)


if __name__ == '__main__':
    main()
