"""Summarise the generation-seed stability test (run locally from the repository root on downloaded results).

Usage: python seed_stability_summary.py STABILITY_DIR SERVER_EVALS_DIR NOMASK_EVALS_DIR OUTPUT_DIR
  STABILITY_DIR     seed-stability output of job 76478 (<arm>/step_<step>.json, real_vs_real.json)
  SERVER_EVALS_DIR  job 75398 results with <arm>/evaluations/step_*/metrics.json
  NOMASK_EVALS_DIR  job 76201/76338 results with graphgps_nomask/evaluations/...
For each checkpoint: 20-seed mean, std, range of the test MMDs (x1000); check that seeds 1234/2345/3456 equal the
server values; compare the sampling std at a fixed checkpoint with the step-to-step std of the training-time
evaluations (48k-96k), and test arm differences at the selected checkpoints with Welch t-tests over 20 seeds.
Writes summary.json and seed-stability.png.
"""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

METRICS = ('mmd_degree', 'mmd_clustering', 'mmd_4orbits', 'mmd_spectral')
NAMES = {'mmd_degree': 'Degree', 'mmd_clustering': 'Clustering', 'mmd_4orbits': '4-orbit', 'mmd_spectral': 'Spectral'}
CHECKPOINTS = [('graphgps', 60800, 'GraphGPS sel.'), ('graphgps', 96000, 'GraphGPS final'),
               ('grit', 64000, 'GRIT sel.'), ('grit', 96000, 'GRIT final'),
               ('gatedgcnplus', 25600, 'GatedGCN+ sel.'), ('gatedgcnplus', 96000, 'GatedGCN+ final'),
               ('graphgps_nomask', 96000, 'No-mask sel.=final')]
COLORS = {'graphgps': '#2a78d6', 'grit': '#eb6834', 'gatedgcnplus': '#1baf7a', 'graphgps_nomask': '#8a3fd1'}
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'


def scores(path, split='test'):
    rows = json.loads(Path(path).read_text())['rows']
    return {r['seed']: {m: 1000 * r['scores'][split][m] for m in METRICS} for r in rows}


def server(evals, arm, step):
    m = json.loads((Path(evals) / arm / 'evaluations' / f'step_{step:09d}' / 'metrics.json').read_text())
    return {r['seed']: {k: 1000 * r['scores']['test'][k] for k in METRICS} for r in m['replicates']}


def late_series(evals, arm):
    out = {m: [] for m in METRICS}
    for p in sorted((Path(evals) / arm / 'evaluations').glob('step_*/metrics.json')):
        s = json.loads(p.read_text())
        if s['optimizer_step'] >= 48000:
            for m in METRICS:
                out[m].append(s['scalars'][f'test/{m}_x1000'])
    return out


def main(stability, evals, nomask_evals, output):
    stability, output = Path(stability), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    floor = json.loads((stability / 'real_vs_real.json').read_text())['scores']
    reference = {m: {'mean': 1000 * float(np.mean([r[m] for r in floor])), 'std': 1000 * float(np.std([r[m] for r in floor], ddof=1)),
                     'q2.5': 1000 * float(np.quantile([r[m] for r in floor], .025)),
                     'q97.5': 1000 * float(np.quantile([r[m] for r in floor], .975))} for m in METRICS}
    summary = {'real_vs_real_x1000': reference, 'checkpoints': {}, 'server_reproduction': {}, 'comparisons': {}}
    seeds = {}
    print('Test MMD x1000 over 20 sampling seeds x 40 graphs: mean, std (CV), [min, max]; std of a 3-seed mean')
    for arm, step, label in CHECKPOINTS:
        values = scores(stability / arm / f'step_{step:09d}.json')
        seeds[(arm, step)] = values
        src = nomask_evals if arm == 'graphgps_nomask' else evals
        logged = server(src, arm, step)
        diff = max(abs(values[s][m] - logged[s][m]) for s in logged for m in METRICS)
        summary['server_reproduction'][f'{arm}@{step}'] = diff
        row = {}
        for m in METRICS:
            v = np.array([values[s][m] for s in values])
            row[m] = {'mean': float(v.mean()), 'std': float(v.std(ddof=1)), 'min': float(v.min()), 'max': float(v.max()),
                      'cv': float(v.std(ddof=1) / v.mean()), 'std_of_3_seed_mean': float(v.std(ddof=1) / np.sqrt(3)),
                      'n': int(len(v))}
        summary['checkpoints'][f'{arm}@{step}'] = row
        print(f'{label:20s} ' + ' | '.join(f"{NAMES[m][:5]} {row[m]['mean']:6.2f}±{row[m]['std']:5.2f} "
                                             f"({100 * row[m]['cv']:.0f}%) [{row[m]['min']:.1f},{row[m]['max']:.1f}]"
                                             for m in METRICS) + f'   server-seed max|diff| {diff:.2e}')
    print('Real vs real (200 subsets): ' + ' | '.join(f"{NAMES[m][:5]} {reference[m]['mean']:.2f}±{reference[m]['std']:.2f}"
                                                     for m in METRICS))
    print('\nStep-to-step std of training-time test MMD (48k-96k, 16 evaluations, 3-seed means) vs sampling std of a 3-seed mean:')
    summary['step_to_step'] = {}
    for arm, step in (('graphgps', 60800), ('grit', 64000), ('gatedgcnplus', 25600)):
        series = late_series(evals, arm)
        row = {}
        for m in METRICS:
            between = float(np.std(series[m], ddof=1))
            sampling = summary['checkpoints'][f'{arm}@{step}'][m]['std_of_3_seed_mean']
            row[m] = {'step_to_step_std': between, 'sampling_std_3seed': sampling,
                      'sampling_share_of_variance': min(1., sampling ** 2 / between ** 2)}
        summary['step_to_step'][arm] = row
        print(f'  {arm:14s} ' + ' | '.join(f"{NAMES[m][:5]} {row[m]['step_to_step_std']:.2f} vs {row[m]['sampling_std_3seed']:.2f}"
                                          f" ({100 * row[m]['sampling_share_of_variance']:.0f}%)" for m in METRICS))
    print('\nArm differences at the selected checkpoints (Welch t-test over 20 seeds each; difference = arm - GraphGPS):')
    pairs = [(('grit', 64000), ('graphgps', 60800)), (('gatedgcnplus', 25600), ('graphgps', 60800)),
             (('graphgps_nomask', 96000), ('graphgps', 60800)), (('grit', 96000), ('graphgps', 96000)),
             (('gatedgcnplus', 96000), ('graphgps', 96000))]
    for a, b in pairs:
        key = f'{a[0]}@{a[1]} - {b[0]}@{b[1]}'
        row = {}
        for m in METRICS:
            x = np.array([seeds[a][s][m] for s in seeds[a]])
            y = np.array([seeds[b][s][m] for s in seeds[b]])
            t = stats.ttest_ind(x, y, equal_var=False)
            row[m] = {'difference': float(x.mean() - y.mean()), 'p': float(t.pvalue)}
        summary['comparisons'][key] = row
        print(f'  {key:38s} ' + ' | '.join(f"{NAMES[m][:5]} {row[m]['difference']:+6.2f} (p={row[m]['p']:.3f})" for m in METRICS))
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), constrained_layout=True)
    for ax, m in zip(axes, METRICS):
        for i, (arm, step, label) in enumerate(CHECKPOINTS):
            v = [seeds[(arm, step)][s][m] for s in seeds[(arm, step)]]
            ax.scatter(np.full(len(v), i) + np.linspace(-.18, .18, len(v)), v, s=12, color=COLORS[arm], alpha=.7)
            ax.plot([i - .3, i + .3], [np.mean(v)] * 2, color=INK, linewidth=1.5)
        r = reference[m]
        ax.axhspan(r['q2.5'], r['q97.5'], color=MUTED, alpha=.15, linewidth=0)
        ax.axhline(r['mean'], color=MUTED, linestyle='--', linewidth=1)
        ax.set_xticks(range(len(CHECKPOINTS)))
        ax.set_xticklabels([c[2] for c in CHECKPOINTS], rotation=55, ha='right', fontsize=8)
        ax.set_title(f'Test MMD {NAMES[m]} x1000', loc='left', fontsize=10, color=INK)
        ax.grid(True, axis='y', color=GRID)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    fig.suptitle('Generation-seed stability: 20 sampling seeds x 40 graphs per checkpoint (dots), mean (bar); '
                 'grey = real-vs-real 95% range of 40-graph training subsets', fontsize=10, color=INK)
    fig.savefig(output / 'seed-stability.png', dpi=120, facecolor='white')
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('WROTE', output / 'summary.json')


if __name__ == '__main__':
    main(*sys.argv[1:5])
