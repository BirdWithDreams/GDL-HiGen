"""Plot evaluation dynamics from per-step metrics.json files (works for interrupted runs).

Usage (repository root):
  python scripts/agent/exp/backbone-ablation/plot_partial.py OUTPUT_PNG TITLE label=color=style=GLOB [...]
Each series is 'label=color=linestyle=glob of evaluations/*/metrics.json'. Lower is better everywhere.
Row 1: validation NLL and its components (coarse, leaf within-community, leaf between-community) and the
train-graph between-community NLL. Rows 2-3: validation and test MMD x1000 with +/- std bands.
"""
import glob
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
MMDS = [('degree', 'Degree'), ('clustering', 'Clustering'), ('4orbits', '4-orbit'), ('spectral', 'Spectral')]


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


def load(pattern):
    rows = {}
    for path in glob.glob(pattern):
        metrics = json.load(open(path))
        rows[metrics['optimizer_step']] = metrics['scalars']
    return [rows[s] | {'step': s} for s in sorted(rows)]


def main(dst, title, specs):
    series = []
    for spec in specs:
        label, color, linestyle, pattern = spec.split('=', 3)
        series.append((label, color, {'dash': (0, (4, 2)), 'solid': '-'}[linestyle], load(pattern)))
    fig, axes = plt.subplots(3, 4, figsize=(16, 10.5), constrained_layout=True)
    top = [('validation/nll', 'Validation NLL'), ('validation/level_0/community_nll', 'Validation NLL: coarse level'),
           ('validation/leaf_community_nll', 'Validation NLL: within-community edges'),
           ('validation/leaf_bipart_nll', 'Validation NLL: between-community edges')]
    for ax, (key, name) in zip(axes[0], top):
        for label, color, ls, rows in series:
            ax.plot([r['step'] for r in rows], [r[key] for r in rows], color=color, linestyle=ls, linewidth=1.8, label=label)
            if key == 'validation/leaf_bipart_nll':
                ax.plot([r['step'] for r in rows], [r['train/eval_leaf_bipart_nll'] for r in rows], color=color,
                        linestyle=':', linewidth=1.4)
        style(ax, name.replace('Validation NLL: between-community edges', 'Between-community NLL (dotted: train)'))
    axes[0, 0].legend(frameon=False, fontsize=8)
    for row, split in ((1, 'validation'), (2, 'test')):
        for col, (metric, name) in enumerate(MMDS):
            ax = axes[row, col]
            for label, color, ls, rows in series:
                x = np.array([r['step'] for r in rows])
                y = np.array([r[f'{split}/mmd_{metric}_x1000'] for r in rows])
                s = np.array([r[f'{split}/mmd_{metric}_std_x1000'] for r in rows])
                ax.fill_between(x, y - s, y + s, color=color, alpha=0.10, linewidth=0)
                ax.plot(x, y, color=color, linestyle=ls, linewidth=1.6)
            style(ax, f'{split.capitalize()} MMD {name} x1000')
    for ax in axes[2]:
        ax.set_xlabel('optimizer step', fontsize=9, color=MUTED)
    fig.suptitle(title, fontsize=11, color=INK)
    fig.savefig(dst, dpi=120, facecolor='white')
    print('WROTE', dst)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
