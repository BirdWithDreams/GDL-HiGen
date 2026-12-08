"""Score the tuning screen (jobs 76481, 76482) against the base arms of job 75398 (run locally, repository root).

Usage: python tuning_summary.py TUNING_RESULTS BASE_RESULTS OUTPUT_DIR
Score (docs/ablation-backbone/TUNING_PLAN.md): for each validation MMD, the mean over the last five evaluations
(19.2k-32k) divided by the base arm's mean over the same steps; the score is the average of the four ratios
(< 1 is better). The noise yardstick is the base arm's own window: the std of its step-to-step values divided by
sqrt(5), relative to its mean, averaged over metrics. Test values over the same window are reported, not used.
Writes tuning-summary.json and tuning-dynamics.png.
"""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

METRICS = ('degree', 'clustering', '4orbits', 'spectral')
WINDOW = [19200, 22400, 25600, 28800, 32000]
GROUPS = {'grit': ['grit_l12', 'grit_do01', 'grit_attn02'],
          'gatedgcnplus': ['gatedgcnplus_l12', 'gatedgcnplus_do02', 'gatedgcnplus_l16_do02']}
STYLE = {'grit': '#eb6834', 'gatedgcnplus': '#1baf7a'}
DASH = ['-', (0, (4, 2)), (0, (1, 1.5))]
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'


def load(folder):
    rows = {}
    for p in (Path(folder) / 'evaluations').glob('step_*/metrics.json'):
        m = json.loads(p.read_text())
        if m['optimizer_step'] <= 32000:
            rows[m['optimizer_step']] = m['scalars']
    return rows


def window(rows, split, metric):
    return np.array([rows[s][f'{split}/mmd_{metric}_x1000'] for s in WINDOW])


def main(tuning, base, output):
    tuning, base, output = Path(tuning), Path(base), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    result = {}
    fig, axes = plt.subplots(2, 4, figsize=(17, 8), constrained_layout=True)
    for row_index, (backbone, arms) in enumerate(GROUPS.items()):
        reference = load(base / backbone)
        ref_val = {m: window(reference, 'validation', m).mean() for m in METRICS}
        ref_test = {m: window(reference, 'test', m).mean() for m in METRICS}
        noise = float(np.mean([window(reference, 'validation', m).std(ddof=1) / np.sqrt(5) / ref_val[m] for m in METRICS]))
        result[backbone] = {'base_window_validation': ref_val, 'base_window_test': ref_test,
                            'noise_relative': noise, 'variants': {}}
        print(f'{backbone}: base window validation ' + ' '.join(f'{m}={ref_val[m]:.2f}' for m in METRICS)
              + f'  | noise yardstick ±{100 * noise:.1f}% of the score')
        for arm in arms:
            rows = load(tuning / arm)
            assert sorted(rows) == list(range(3200, 32001, 3200)), (arm, sorted(rows))
            val = {m: window(rows, 'validation', m).mean() for m in METRICS}
            test = {m: window(rows, 'test', m).mean() for m in METRICS}
            ratio = {m: val[m] / ref_val[m] for m in METRICS}
            score = float(np.mean(list(ratio.values())))
            test_score = float(np.mean([test[m] / ref_test[m] for m in METRICS]))
            result[backbone]['variants'][arm] = {'validation_window': val, 'test_window': test, 'ratio': ratio,
                                                 'score': score, 'test_score': test_score,
                                                 'beats_noise': bool(score < 1 - 2 * noise),
                                                 'nodes_window': float(np.mean([rows[s]['generation/nodes_mean'] for s in WINDOW])),
                                                 'validation_nll_32k': rows[32000]['validation/nll']}
            print(f'  {arm:24s} score {score:.3f} (test {test_score:.3f}) ratios ' +
                  ' '.join(f'{m}={ratio[m]:.2f}' for m in METRICS) +
                  f"  val NLL@32k {rows[32000]['validation/nll']:.2f}  nodes {result[backbone]['variants'][arm]['nodes_window']:.1f}")
        for col, m in enumerate(METRICS):
            ax = axes[row_index, col]
            steps = sorted(s for s in reference if s <= 32000)
            ax.plot(steps, [reference[s][f'validation/mmd_{m}_x1000'] for s in steps], color=INK, linewidth=2,
                    label=f'{backbone} (75398 setting)')
            for dash, arm in zip(DASH, arms):
                rows = load(tuning / arm)
                ax.plot(sorted(rows), [rows[s][f'validation/mmd_{m}_x1000'] for s in sorted(rows)],
                        color=STYLE[backbone], linestyle=dash, linewidth=1.6, label=arm)
            ax.axvspan(WINDOW[0], WINDOW[-1], color=MUTED, alpha=.08, linewidth=0)
            ax.set_title(f'{backbone}: validation MMD {m} x1000', loc='left', fontsize=10, color=INK)
            ax.grid(True, color=GRID)
            ax.set_axisbelow(True)
            for side in ('top', 'right'):
                ax.spines[side].set_visible(False)
            ax.tick_params(colors=MUTED, labelsize=8)
        axes[row_index, 0].legend(frameon=False, fontsize=8)
    fig.suptitle('Tuning screen, 32k updates, identical data stream to job 75398 (lower is better; shaded = scoring window '
                 '19.2k-32k)', fontsize=11, color=INK)
    fig.savefig(output / 'tuning-dynamics.png', dpi=120, facecolor='white')
    (output / 'tuning-summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print('WROTE', output / 'tuning-summary.json')


if __name__ == '__main__':
    main(*sys.argv[1:4])
