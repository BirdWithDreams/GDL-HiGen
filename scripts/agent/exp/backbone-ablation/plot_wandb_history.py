"""Plot the backbone-ablation metric dynamics from a history JSON written by fetch_wandb_history.py.

Usage: python plot_wandb_history.py HISTORY_JSON OUTPUT_PNG [SELECTION_JSON]
Row 1: training loss (rolling mean over raw logs), train-eval vs validation NLL, validation NLL by level.
Rows 2-3: validation and test MMD x1000, line = mean over 3 sampling seeds, band = +/- std.
A star marks each arm's `single` checkpoint (lowest rank-sum of the four validation MMDs, ties -> earliest;
utils.evaluate_metrics.select_checkpoints). The test set is never used for selection.
Lower is better everywhere.
"""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from utils.evaluate_metrics import select_checkpoints  # noqa: E402

ARMS = [('graphgps', 'GraphGPS (baseline)', '#2a78d6'),
        ('grit', 'GRIT', '#eb6834'),
        ('gatedgcnplus', 'GatedGCN+', '#1baf7a')]
MMDS = [('degree', 'Degree'), ('clustering', 'Clustering'), ('4orbits', '4-orbit'), ('spectral', 'Spectral')]
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'


def series(rows, key):
    pts = sorted((r['step'], r[key]) for r in rows if key in r)
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def style(ax, title):
    ax.set_title(title, fontsize=10, color=INK, loc='left')
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v / 1000:g}k'))


def selection(rows):
    out = {'out_dev': {}, 'out_test': {}}
    for r in rows:
        if 'validation/mmd_degree_x1000' in r:
            out['out_dev'][r['step']] = {m: r[f'validation/mmd_{m}_x1000'] for m, _ in MMDS}
            out['out_test'][r['step']] = {m: r[f'test/mmd_{m}_x1000'] for m, _ in MMDS}
    return select_checkpoints(out, [m for m, _ in MMDS])


def main(src, dst, selection_path=None):
    data = json.load(open(src))
    chosen = {arm: selection(data[arm]['rows']) for arm, _, _ in ARMS}
    fig, axes = plt.subplots(3, 4, figsize=(16, 10.5), constrained_layout=True)
    last = max(r['step'] for r in data['graphgps']['rows'])

    ax = axes[0, 0]
    for arm, label, color in ARMS:
        x, y = series(data[arm]['rows'], 'loss/train')
        k = 25
        ax.plot(x[k - 1:], np.convolve(y, np.ones(k) / k, mode='valid'), color=color, linewidth=2, label=label)
    style(ax, f'Training loss (rolling mean of {k} logs)')
    ax.legend(loc='upper right', frameon=False, fontsize=9)

    ax = axes[0, 1]
    for arm, label, color in ARMS:
        for key, dash in (('loss/train_eval', (0, (3, 2))), ('loss/validation', '-')):
            x, y = series(data[arm]['rows'], key)
            ax.plot(x, y, color=color, linewidth=2, linestyle=dash)
    ax.legend(handles=[Line2D([], [], color=MUTED, linewidth=2, linestyle='-', label='validation (32 held-out)'),
                       Line2D([], [], color=MUTED, linewidth=2, linestyle=(0, (3, 2)), label='train graphs')],
              loc='upper left', frameon=False, fontsize=8)
    style(ax, 'NLL: train graphs vs validation')
    for col, (key, title) in enumerate([('loss/validation_coarse', 'Validation NLL, coarse level'),
                                        ('loss/validation_leaf', 'Validation NLL, leaf level')], start=2):
        for arm, label, color in ARMS:
            x, y = series(data[arm]['rows'], key)
            ax = axes[0, col]
            ax.plot(x, y, color=color, linewidth=2)
        style(axes[0, col], title)

    for row, split in ((1, 'validation'), (2, 'test')):
        for col, (metric, name) in enumerate(MMDS):
            ax = axes[row, col]
            for arm, label, color in ARMS:
                rows = data[arm]['rows']
                x, y = series(rows, f'{split}/mmd_{metric}_x1000')
                s = series(rows, f'{split}/mmd_{metric}_std_x1000')[1]
                ax.fill_between(x, y - s, y + s, color=color, alpha=0.12, linewidth=0)
                ax.plot(x, y, color=color, linewidth=1.6)
                step = chosen[arm]['single']['epoch']
                ax.plot([step], [y[list(x).index(step)]], marker='*', markersize=13, color=color,
                        markeredgecolor='white', markeredgewidth=1.0, zorder=5)
            style(ax, f'{split.capitalize()} MMD {name} ×1000')
    for ax in axes[2]:
        ax.set_xlabel('optimizer step', fontsize=9, color=MUTED)
    fig.suptitle(f'SBM backbone ablation, seed 1234, W&B history to step {last:,} '
                 f'(lower is better; band = std over 3 sampling seeds; '
                 f'★ = checkpoint chosen by validation rank-sum)', fontsize=11, color=INK)
    fig.savefig(dst, dpi=130, facecolor='white')
    print('WROTE', dst)
    summary = {arm: {'run_id': data[arm]['id'], 'single': chosen[arm]['single'], 'final': chosen[arm]['final'],
                     'released': chosen[arm]['released']} for arm, _, _ in ARMS}
    if selection_path:
        Path(selection_path).write_text(json.dumps(summary, indent=2) + '\n')
        print('WROTE', selection_path)
    for arm, info in summary.items():
        print(arm, 'single', info['single']['epoch'], {k: round(v, 2) for k, v in info['single']['test'].items()},
              'final', {k: round(v, 2) for k, v in info['final']['test'].items()})


if __name__ == '__main__':
    main(*sys.argv[1:4])
