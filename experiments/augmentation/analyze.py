"""Validate and summarize a completed matched augmentation study."""
import argparse
import json
import math
from pathlib import Path
import statistics

from experiments.augmentation.run_study import (AUG_SEEDS, CONFIG, EPOCHS, KINDS, METRICS, ORDER_SEEDS,
    SOURCE, TRAIN_SEEDS, checkpoint_hashes, digest, freeze, load, valid_conditional, valid_training,
    verified_evaluation, verify_source_archive, write)


def average(values):
    return statistics.mean(values)


def stdev(values):
    return statistics.stdev(values) if len(values) > 1 else 0.0


def collect(study):
    frozen = load(study / 'inputs.json')
    inputs = Path(frozen['input_path'])
    if freeze(inputs) != frozen:
        raise ValueError('Study inputs or execution environment no longer match the frozen record')
    verify_source_archive(study / 'source.zip', frozen['source'])
    expected = set(load(SOURCE / 'split_manifest.json')['splits']['test'])
    names = ['clean'] + [f'{kind}_{seed}' for kind in KINDS for seed in ORDER_SEEDS]
    rows = {}
    reference_audit = None
    for arm in ('control', 'augmented'):
        rows[arm] = {}
        for index, seed in enumerate(TRAIN_SEEDS):
            cell = study / arm / f'seed_{seed}'
            receipt = load(cell / 'completed.json')
            run, evaluation = Path(receipt['training']), Path(receipt['evaluation'])
            aug = AUG_SEEDS[index] if arm == 'augmented' else None
            if not valid_training(run, seed, aug, frozen):
                raise ValueError(f'Incomplete training: {cell}')
            binding = {'training': str(run), 'checkpoint_sha256': checkpoint_hashes(run, seed)}
            if not verified_evaluation(evaluation, binding):
                raise ValueError(f'Incomplete MMD evaluation: {cell}')
            audit = load(evaluation / 'audit.json')
            pair = (audit['settings'], audit['split'])
            if reference_audit is None:
                reference_audit = pair
            if pair != reference_audit:
                raise ValueError(f'MMD settings or split differ: {cell}')
            results = load(evaluation / 'results.json')
            epoch = results['selected_epoch']
            checkpoint = run / 'checkpoints/enzyme' / f'-seed_{seed}' / f'model_snapshot_{epoch:07}.pth'
            if set(receipt['conditional']) != set(names):
                raise ValueError(f'Incomplete held-out conditions: {cell}')
            conditional = {}
            for name in names:
                record = receipt['conditional'][name]
                path = Path(record['path'])
                cache = SOURCE.resolve() if name == 'clean' else (inputs / name / 'enzyme').resolve()
                if digest(path) != record['sha256'] or not valid_conditional(path, checkpoint, cache, expected):
                    raise ValueError(f'Conditional evaluation altered or incomplete: {path}')
                data = load(path)
                if data['config_sha256'] != digest(run / 'input.yaml') or data['split'] != audit['split']:
                    raise ValueError(f'Conditional config or split mismatch: {path}')
                conditional[name] = {r['graph_id']: r['conditional_loss_sum'] for r in data['graphs']}
            rows[arm][str(seed)] = {'selected_epoch': epoch,
                'mmd_mean': {m: average(r['scores'][m] for r in results['test']) for m in METRICS},
                'mmd_generation_sd': {m: stdev([r['scores'][m] for r in results['test']]) for m in METRICS},
                'conditional': conditional, 'training': str(run), 'evaluation': str(evaluation),
                'conditional_paths': receipt['conditional']}
    return rows


def summarize(rows):
    summary = {'mmd': {}, 'conditional': {}}
    for metric in METRICS:
        arms = {}
        for arm in rows:
            models = [rows[arm][str(s)]['mmd_mean'][metric] for s in TRAIN_SEEDS]
            arms[arm] = {'mean': average(models), 'model_sd': stdev(models), 'per_model': models,
                         'mean_generation_sd': average(rows[arm][str(s)]['mmd_generation_sd'][metric] for s in TRAIN_SEEDS)}
        delta = [b - a for a, b in zip(arms['control']['per_model'], arms['augmented']['per_model'])]
        summary['mmd'][metric] = {**arms, 'paired_aug_minus_control': {'mean': average(delta), 'model_sd': stdev(delta), 'values': delta}}
    for kind in ('clean', *KINDS):
        arms = {}
        for arm in rows:
            model_rows = []
            for seed in TRAIN_SEEDS:
                conditions = rows[arm][str(seed)]['conditional']
                clean = conditions['clean']
                graph_ids = sorted(clean)
                orderings = ['clean'] if kind == 'clean' else [f'{kind}_{s}' for s in ORDER_SEEDS]
                clean_mean = average(clean.values())
                values = [average(conditions[name][gid] for gid in graph_ids) for name in orderings]
                # Absolute change is computed per graph and order, then averaged, not after cancellation.
                absolute = average(abs(conditions[name][gid] - clean[gid]) for name in orderings for gid in graph_ids)
                model_rows.append({'clean_mean': clean_mean, 'mean': average(values),
                                   'signed_delta': average(values) - clean_mean,
                                   'absolute_graph_delta': absolute, 'ordering_sd': stdev(values),
                                   'ordering_means': values})
            arms[arm] = {'models': model_rows, 'mean': average(v['mean'] for v in model_rows),
                         'model_sd': stdev([v['mean'] for v in model_rows]),
                         'signed_delta': average(v['signed_delta'] for v in model_rows),
                         'absolute_graph_delta': average(v['absolute_graph_delta'] for v in model_rows),
                         'mean_ordering_sd': average(v['ordering_sd'] for v in model_rows)}
        paired = [b['mean'] - a['mean'] for a,b in zip(arms['control']['models'], arms['augmented']['models'])]
        sensitivity = [b['absolute_graph_delta'] - a['absolute_graph_delta']
                       for a,b in zip(arms['control']['models'], arms['augmented']['models'])]
        summary['conditional'][kind] = {**arms, 'paired_aug_minus_control': {'mean': average(paired), 'model_sd': stdev(paired), 'values': paired},
                                        'paired_absolute_shift_difference': {'mean': average(sensitivity),
                                                                             'model_sd': stdev(sensitivity), 'values': sensitivity}}
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True, help='New JSON file')
    p.add_argument('--report', type=Path, required=True, help='New dated Markdown report')
    args = p.parse_args()
    if args.output.exists() or args.report.exists():
        p.error('Output and report must both be new')
    study = args.study.resolve()
    rows = collect(study)
    summary = summarize(rows)
    result = {'study': str(study), 'inputs_sha256': digest(study / 'inputs.json'), 'summary': summary,
              'models': rows, 'estimands': {'mmd': 'unconditional generated-graph quality',
              'conditional': 'single-graph teacher-forced conditional edge-loss proxy, not graph NLL'}}
    lines = [f'# Augmentation study — {args.report.stem}', '',
        f'Study `{study}` compares six models on the topology-grouped 360/89/113 split. Training seeds are 1234–1236; augmentation seeds are 9101–9103; held-out ordering seeds are 7678–7680; generation seeds are 1234–1236. See `{args.output}` for per-model results and source paths.', '',
        'Each 1,000-epoch model selects from epochs 400, 600, 800 and 1000 by minimum mean validation MMD over degree, clustering, orbit and spectral metrics and three generation seeds. Test metrics use the same saved generation batches, 112 graphs per seed and gaussian_tv. The existing false-connectivity NumEdges_None generator is exploratory.', '',
        '| MMD metric | Control mean ± model SD | Augmented mean ± model SD | Paired augmented − control ± model SD | Mean generation SD control / augmented |',
        '| --- | ---: | ---: | ---: | ---: |']
    for metric, row in summary['mmd'].items():
        a,b,d = row['control'],row['augmented'],row['paired_aug_minus_control']
        lines.append(f"| {metric} | {a['mean']:.6f} ± {a['model_sd']:.6f} | {b['mean']:.6f} ± {b['model_sd']:.6f} | {d['mean']:+.6f} ± {d['model_sd']:.6f} | {a['mean_generation_sd']:.6f} / {b['mean_generation_sd']:.6f} |")
    lines += ['', 'MMD measures unconditional generation quality; it is not conditioned on held-out input ordering. Generation SDs describe replicates within trained models; model SDs use three independent training seeds.', '',
        '| Held-out order | Control conditional mean ± model SD | Augmented conditional mean ± model SD | Paired augmented − control ± model SD | Absolute graph shift control / augmented | Paired absolute-shift difference ± model SD |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for kind, row in summary['conditional'].items():
        a,b,d = row['control'],row['augmented'],row['paired_aug_minus_control']
        sensitivity = row['paired_absolute_shift_difference']
        lines.append(f"| {kind} | {a['mean']:.6f} ± {a['model_sd']:.6f} | {b['mean']:.6f} ± {b['model_sd']:.6f} | {d['mean']:+.6f} ± {d['model_sd']:.6f} | {a['absolute_graph_delta']:.6f} / {b['absolute_graph_delta']:.6f} | {sensitivity['mean']:+.6f} ± {sensitivity['model_sd']:.6f} |")
    lines += ['', 'Conditional scores average sums across test graphs and ordering seeds; absolute shifts are computed per graph before averaging. Full per-model signed shifts and ordering variability are in the JSON. The score omits root, count, stopping and output-transform probabilities, is not graph NLL, and uses one graph per batch because batch invariance failed. Order seeds may produce identical realized orders for small communities.', '',
        'The analysis verified input hashes, graph memberships and split audits, checkpoint hashes and validation selection, saved MMD samples and failure audits, conditional checkpoint bindings, finite graph scores and all 13 conditions per model. It does not establish the cause of any difference. Three trained seeds limit uncertainty; ordering draws and generation replicates are not independent trained models. The hierarchy is fixed and these interventions do not reproduce an unrestricted global shuffle.', '']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    write(args.output, result)
    args.report.write_text('\n'.join(lines))
    print(f'Wrote {args.output} and {args.report}')


if __name__ == '__main__':
    main()
