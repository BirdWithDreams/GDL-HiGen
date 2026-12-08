"""Redraw the final-report figures from saved results (no model is run).

Usage (from the repository root):
    python scripts/agent/report/final-report/make_figures.py NEWDS_ANALYSIS_JSON

NEWDS_ANALYSIS_JSON is reports/main-experiments-v1/final-analysis/analysis-data.json from the
new-datasets branch (extract it with `git show origin/new-datasets:<path> > file`).

Writes PDF figures to artifacts/reports/final-report/figures/:
    noise.pdf      test MMD over 20 sampling seeds at fixed SBM checkpoints, with the paper value
    backbone.pdf   test MMD during training for four backbones on SBM
    regimes.pdf    WS/BA quality against simple baselines, diversity, and IMDB partition pairs
"""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.lines
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / 'artifacts/reports/final-report/figures'
STAB = ROOT / 'exp/ablation_backbone/final-20261129/backbone-ablation-higenm-20261124/seed-stability'
HIST = ROOT / 'exp/ablation_backbone/wandb-history/history-final-20261122.json'
L12 = ROOT / 'artifacts/reports/ablation-backbone/tuning-l12-96k'

METRICS = ['degree', 'clustering', '4orbits', 'spectral']
TITLES = {'degree': 'Degree', 'clustering': 'Clustering', '4orbits': '4-orbit', 'spectral': 'Spectral'}
PAPER = {'degree': 1.90, 'clustering': 49.80, '4orbits': 35.20, 'spectral': 4.60}
INK, MUTED, GRID, BAND = '#1a1a1a', '#5a5a5a', '#e6e6e6', '#cfcfcf'
C = {'graphgps': '#2a78d6', 'grit': '#e8692f', 'gated8': '#1baf7a', 'gated12': '#7a4fc9', 'nomask': '#8c8c8c'}

plt.rcParams.update({
    'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': MUTED,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'pdf.fonttype': 42, 'font.family': 'sans-serif',
})


def style(ax, title=None):
    if title:
        ax.set_title(title, loc='left', color=INK)
    ax.grid(True, axis='y', color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def real_vs_real():
    scores = json.loads((STAB / 'real_vs_real.json').read_text())['scores']
    out = {}
    for m in METRICS:
        v = 1000 * np.array([s[f'mmd_{m}'] for s in scores])
        out[m] = (float(np.quantile(v, .025)), float(v.mean()), float(np.quantile(v, .975)))
    return out


def noise_figure(ref):
    checkpoints = [('graphgps', 60800, 'sel.', C['graphgps']),
                   ('graphgps', 96000, 'final', C['graphgps']),
                   ('grit', 64000, 'sel.', C['grit']),
                   ('grit', 96000, 'final', C['grit'])]
    data = {}
    for arm, step, _, _ in checkpoints:
        rows = json.loads((STAB / arm / f'step_{step:09d}.json').read_text())['rows']
        data[(arm, step)] = {m: 1000 * np.array([r['scores']['test'][f'mmd_{m}'] for r in rows]) for m in METRICS}
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.05), constrained_layout=True)
    rng = np.random.default_rng(0)
    for ax, m in zip(axes, METRICS):
        lo, mean, hi = ref[m]
        ax.axhspan(lo, hi, color=BAND, alpha=.6, linewidth=0, label='Real vs. real (95% range)')
        ax.axhline(mean, color=MUTED, linestyle='--', linewidth=.8)
        ax.axhline(PAPER[m], color=INK, linestyle='-.', linewidth=1.0, label='Paper (HiGen)')
        for i, (arm, step, label, color) in enumerate(checkpoints):
            v = data[(arm, step)][m]
            ax.scatter(i + rng.uniform(-.17, .17, len(v)), v, s=7, color=color, alpha=.75, linewidth=0)
            ax.plot([i - .28, i + .28], [v.mean()] * 2, color=INK, linewidth=1.2)
        ax.set_xticks(range(len(checkpoints)), [c[2] for c in checkpoints])
        ax.set_xlim(-.6, len(checkpoints) - .4)
        ax.axvline(1.5, color=GRID, linewidth=.8)
        style(ax, f'{TITLES[m]} MMD ×10³')
    handles, labels = axes[0].get_legend_handles_labels()
    for name, color in (('GraphGPS', C['graphgps']), ('GRIT', C['grit'])):
        handles.append(matplotlib.lines.Line2D([], [], marker='o', linestyle='', markersize=3.5, color=color))
        labels.append(name)
    fig.legend(handles, labels, loc='outside upper center', ncol=4, frameon=False)
    fig.savefig(OUT / 'noise.pdf')
    plt.close(fig)


def history_series(rows, m):
    pts = sorted((r['step'], r[f'test/mmd_{m}_x1000']) for r in rows if f'test/mmd_{m}_x1000' in r)
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def l12_series(m):
    pts = []
    for p in sorted(L12.glob('step_*/metrics.json')):
        s = json.loads(p.read_text())
        pts.append((s['optimizer_step'], s['scalars'][f'test/mmd_{m}_x1000']))
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def smooth(y, k=3):
    pad = np.pad(y, (k // 2, k // 2), mode='edge')
    return np.convolve(pad, np.ones(k) / k, mode='valid')


def backbone_figure(ref):
    hist = json.loads(HIST.read_text())
    arms = [('graphgps', 'GraphGPS (attention)', C['graphgps']), ('grit', 'GRIT (attention)', C['grit']),
            ('gatedgcnplus', 'GatedGCN+, 8 layers', C['gated8']), ('l12', 'GatedGCN+, 12 layers', C['gated12'])]
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.0), constrained_layout=True)
    for ax, m in zip(axes, METRICS):
        lo, mean, hi = ref[m]
        ax.axhspan(lo, hi, color=BAND, alpha=.6, linewidth=0)
        for arm, label, color in arms:
            x, y = l12_series(m) if arm == 'l12' else history_series(hist[arm]['rows'], m)
            ax.plot(x, smooth(y), color=color, linewidth=1.3, label=label)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v / 1000:g}k'))
        ax.set_xticks([0, 32000, 64000, 96000])
        ax.set_xlabel('Training updates')
        style(ax, f'{TITLES[m]} MMD ×10³')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=4, frameon=False)
    fig.savefig(OUT / 'backbone.pdf')
    plt.close(fig)


def regimes_figure(path):
    R = json.loads(Path(path).read_text())['records']
    conds = ['ws0', 'ws01', 'ws1', 'ba']
    names = {'ws0': 'WS\np=0', 'ws01': 'WS\np=0.1', 'ws1': 'WS\np=1', 'ba': 'BA'}
    colors = {'ws0': '#0072B2', 'ws01': '#009E73', 'ws1': '#E69F00', 'ba': '#CC79A7'}

    def rows(c, step=15000):
        return [r for r in R['rows'] if r['condition'] == c and r['split'] == 'test' and r['step'] == step]

    def calib(c, method, metric):
        return next(a['mean'] for a in R['calibration_aggregate']
                    if a['cohort'] == c and a['split'] == 'test' and a['method'] == method and a['metric'] == metric)

    fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.05), constrained_layout=True,
                             gridspec_kw={'width_ratios': [1, 1, 1, .9]})
    for ax, metric, title in zip(axes[:2], ['psd_mmd2_degree', 'psd_mmd2_clustering'],
                                 ['(a) Degree MMD²', '(b) Clustering MMD²']):
        for i, c in enumerate(conds):
            v = np.array([r[metric] for r in rows(c)])
            ax.bar(i, v.mean(), color=colors[c], alpha=.7, width=.65)
            ax.scatter(i + np.linspace(-.15, .15, len(v)), v, color=INK, s=6, zorder=3)
        for method, marker, label, color in [('er_train_joint', 'x', 'Random graph (ER)', '#444444'),
                                             ('degree_switch_train', 'D', 'Degree-preserving rewiring', '#882255')]:
            ax.plot(range(4), [calib(c, method, metric) for c in conds], linestyle=':', marker=marker,
                    markersize=3.5, linewidth=.9, color=color, label=label)
        ax.set_xticks(range(4), [names[c] for c in conds])
        style(ax, title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncol=2, frameon=False)
    ax = axes[2]
    for i, c in enumerate(conds):
        v = np.array([r['exact_topology_classes'] for r in rows(c)])
        ax.bar(i, v.mean(), color=colors[c], alpha=.7, width=.65)
        ax.scatter(i + np.linspace(-.15, .15, len(v)), v, color=INK, s=6, zorder=3)
    ax.axhline(60, color=MUTED, linestyle=':', linewidth=.8)
    ax.set_xticks(range(4), [names[c] for c in conds])
    ax.set_ylim(0, 65)
    style(ax, '(c) Distinct graphs out of 60')
    ax = axes[3]
    for seed in sorted({r['seed'] for r in R['rows'] if r['condition'] == 'imdb-a'}):
        vals = [next(r['psd_mmd2_clustering'] for r in rows(c) if r['seed'] == seed) for c in ['imdb-a', 'imdb-b']]
        ax.plot([0, 1], vals, marker='o', markersize=3.5, color='#D55E00', linewidth=1)
    ax.set_xticks([0, 1], ['Partition\nA', 'Partition\nB'])
    ax.set_xlim(-.35, 1.35)
    style(ax, '(d) IMDB, clustering')
    fig.savefig(OUT / 'regimes.pdf')
    plt.close(fig)


def main(newds):
    OUT.mkdir(parents=True, exist_ok=True)
    ref = real_vs_real()
    noise_figure(ref)
    backbone_figure(ref)
    regimes_figure(newds)
    print('WROTE', *(OUT / n for n in ('noise.pdf', 'backbone.pdf', 'regimes.pdf')))


if __name__ == '__main__':
    main(sys.argv[1])
