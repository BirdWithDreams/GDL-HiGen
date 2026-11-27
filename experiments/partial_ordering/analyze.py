"""Report paired structural MMD changes against realized training-cache strength."""
import argparse
from pathlib import Path
import statistics

from experiments.partial_ordering.ordering import STRENGTHS
from experiments.partial_ordering.prepare import INTERMEDIATE, digest, write_json
from experiments.partial_ordering.run_study import (
    BASE, INPUTS, METRICS, ROOT, SEEDS, checkpoint_hashes, load, loader_order, matching_config,
    preflight, verify_evaluation, verify_training,
)


def summarize(preparation, models):
    points = []
    for p in STRENGTHS:
        counts = preparation['split_counts'][str(p)]['train']
        moved = sum(item['moved'] for item in counts.values())
        eligible = sum(item['eligible'] for item in counts.values())
        point = {'nominal_percent': p, 'realized_percent': 100 * moved / eligible, 'training_counts': counts,
                 'models': {}, 'metrics': {}}
        for seed, model in models.get(p, {}).items():
            evaluation = Path(model['evaluation'])
            result = load(evaluation / 'results.json')
            metric_replicates = {m: [row['scores'][m] for row in result['test']] for m in METRICS}
            point['models'][seed] = {**model, 'selected_epoch': result['selected_epoch'],
                                    'test_mean': {m: statistics.mean(values) for m, values in metric_replicates.items()},
                                    'generation_sd': {m: statistics.stdev(values) for m, values in metric_replicates.items()}}
        if point['models']:
            for m in METRICS:
                deltas = {seed: point['models'][seed]['test_mean'][m] - points[0]['models'][seed]['test_mean'][m]
                          if p else 0.0 for seed in SEEDS}
                point['metrics'][m] = {'deltas': deltas, 'paired_mean': statistics.mean(deltas.values()),
                                       'paired_sd': statistics.stdev(deltas.values()),
                                       'mean_generation_sd': statistics.mean(row['generation_sd'][m]
                                                                             for row in point['models'].values())}
        points.append(point)
    return points


def render_plot(points, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    complete = all(point['metrics'] for point in points)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), sharex=True, layout='constrained')
    for ax, m in zip(axes.flat, METRICS):
        xs = [point['realized_percent'] for point in points if point['metrics']]
        for seed, color in zip(SEEDS, ('#6d5194', '#087979', '#b35a35')):
            ys = [point['metrics'][m]['deltas'][seed] for point in points if point['metrics']]
            ax.plot(xs, ys, marker='o', markersize=4, linestyle='-' if complete else 'none', alpha=.7,
                    linewidth=1, color=color, label=f'Train seed {seed}')
        means = [point['metrics'][m]['paired_mean'] for point in points if point['metrics']]
        errors = [point['metrics'][m]['paired_sd'] for point in points if point['metrics']]
        ax.errorbar(xs, means, yerr=errors, fmt='D', linestyle='-' if complete else 'none', markersize=4,
                    color='#172432', linewidth=1.3, capsize=3, label='Paired mean ± SD')
        ax.axhline(0, color='.45', linestyle=':', linewidth=1)
        ax.set_xticks([point['realized_percent'] for point in points],
                      [f'{point["realized_percent"]:.1f}' for point in points])
        ax.set_title(m.capitalize(), loc='left')
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('ENZYMES partial-ordering sensitivity' if complete else
                 'ENZYMES ordering sensitivity — measured endpoints only', x=.04, ha='left', fontweight='bold')
    fig.supxlabel('Realized training-cache strength (% of eligible positions moved)')
    fig.supylabel('Test MMD change from matched BFSDC')
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def render_report(path, points, source, plot_path):
    complete = all(point['metrics'] for point in points)
    lines = ['# Exploratory fixed-hierarchy partial-ordering comparison', '',
             f'Input preparation, per-arm configs and mappings, independent topology audit and diagnostics '
             f'are in `{source}`. '
             f'The paired MMD plot is `{plot_path}`.', '',
             'Train, validation and test have the same 360/89/113 topology-grouped split (seed 1234). '
             'The fixed endpoint and subset priority seed is 5678. Training and generation each use '
             'seeds 1234–1236. Every model uses CPU, false connectivity, 1,000 epochs and the existing '
             'exploratory NumEdges_None generator. Each model chooses from epochs 400, 600, 800 and 1000 by '
             'minimum mean of degree, clustering, orbit and spectral validation MMD across three '
             'generation replicates. Metrics use gaussian_tv.', '',
             '| Nominal | Moved leaf nodes | Moved parent blocks | Pooled realized strength | Models scored |',
             '| ---: | ---: | ---: | ---: | ---: |']
    for point in points:
        lines.append(f'| {point["nominal_percent"]}% | ' + ' | '.join(
            f'{point["training_counts"][level]["moved"]}/{point["training_counts"][level]["eligible"]}'
            for level in ('leaf', 'parent')) + f' | {point["realized_percent"]:.2f}% | {len(point["models"])} |')
    lines += ['', '| Nominal | Metric | Paired Δ mean ± sample SD across trained models | Mean within-model generation SD |',
              '| ---: | --- | ---: | ---: |']
    for point in points:
        for m, values in point['metrics'].items():
            lines.append(f'| {point["nominal_percent"]}% | {m} | {values["paired_mean"]:+.6f}'
                         f' ± {values["paired_sd"]:.6f} | {values["mean_generation_sd"]:.6f} |')
    lines += ['', 'For each training seed, Δ subtracts the BFSDC model’s mean held-out MMD from the arm model’s '
              'mean over the same three generation seeds. Negative values favor the arm. Sample SD describes the '
              'three paired training-seed differences. Each model’s generation SD is calculated over its three '
              'generation replicates and then averaged across the models in each arm.', '',
              '| Nominal | Training seed | Selected epoch | Recorded training platform | Provenance and evaluation |',
              '| ---: | ---: | ---: | --- | --- |']
    for point in points:
        for seed, item in point['models'].items():
            evaluation = Path(item['evaluation'])
            lines.append(f'| {point["nominal_percent"]}% | {seed} | {item["selected_epoch"]} | {item["platform"]}'
                         f' | Training `{item["training"]}`, evaluation `{evaluation}` |')
    lines += ['', 'Preparation checked weighted adjacency, community membership and hierarchy links for 562 '
              'graphs at all five strengths. The 0% and 100% reconstructions agree with the archived endpoint '
              'orders. The independent split audit found 562 same-ID isomorphism matches per intermediate arm '
              'and zero cross-split matches. Each intermediate arm passed a one-step CPU diagnostic with '
              'changed parent targets, finite loss and gradients, a reloaded checkpoint and one nonempty '
              'generated graph.', '',
              'Evaluation directories contain results, settings/split audits and saved samples. '
              'The checks require complete candidate epochs, matching audits, finite MMD, complete graph counts '
              'and zero recorded ORCA failures. Training source, configuration, cache, loader order and '
              'checkpoint hashes were checked against the archived records. BFSDC and the all-level endpoint '
              'were trained under different macOS versions. This is a comparability limitation.', '']
    if not complete:
        lines += ['Only the two completed reference arms are plotted. The 25%, 50% and 75% arms have no full-run '
                  'results, so dose-response shape and monotonicity remain open.', '']
    lines += ['One fixed permutation draw, three training seeds and the exploratory generator limit the scope of '
              'inference. The design jointly changes leaf and parent orders. The aggregate MMD outcomes do not '
              'support effects by community size or modularity, or a comparison to GRAN. No conditional loss '
              'was used. See section 6 of TODO_NEXT.md and the original TODO.md for the remaining ablations.', '']
    with path.open('x') as report:
        report.write('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=INPUTS)
    parser.add_argument('--study', type=Path)
    parser.add_argument('--output', type=Path, required=True, help='New directory for plot and paired results')
    parser.add_argument('--report', type=Path, required=True, help='New dated report under reports/')
    args = parser.parse_args()
    if args.report.exists() or args.output.exists():
        parser.error('Use new output and report paths')
    inputs = args.inputs.resolve()
    preparation, configs, files, models, current_source, packages = preflight(inputs)
    if args.study is not None:
        study = args.study.resolve()
        frozen = load(study / 'inputs.json')
        if (frozen['preparation_sha256'] != digest(inputs / 'preparation.json')
                or frozen['split_audit_sha256'] != digest(inputs / 'split_audit.json')):
            raise ValueError('Study does not match the prepared inputs')
        for p in INTERMEDIATE:
            models[p] = {}
            for seed in SEEDS:
                item = load(study / f'p{p:03}/seed_{seed}/completed.json')
                evaluation = Path(item['evaluation'])
                reference = Path(models[0][seed]['evaluation'])
                cache = configs[p].parent / 'enzyme'
                run = Path(item['training'])
                recorded_os = verify_training(run, seed, preparation['seed'], cache, files[p],
                                              matching_config(configs[p]), current_source, packages)
                if item['platform'] != recorded_os or loader_order(run, cache) != loader_order(
                        Path(models[0][seed]['training']), ROOT / BASE):
                    raise ValueError(f'Unexpected training platform record or loader order: {run}')
                verify_evaluation(evaluation, reference)
                if load(evaluation / 'checkpoint_binding.json') != {
                    'training': item['training'], 'checkpoint_sha256': checkpoint_hashes(run, seed),
                    'reference': str(reference),
                }:
                    raise ValueError(f'Unexpected checkpoint binding: {evaluation}')
                models[p][seed] = item
    points = summarize(preparation, models)
    args.output.mkdir(parents=True, exist_ok=False)
    plot_path = args.output / 'paired_mmd.png'
    render_plot(points, plot_path)
    write_json(args.output / 'paired_mmd.json', points)
    render_report(args.report, points, inputs, plot_path)
    print(f'Wrote {args.report} and {plot_path}')


if __name__ == '__main__':
    main()
