"""Final checkpoint selection and dynamics plots for the paper-split and mask-control comparisons.

Usage (repository root): python scripts/agent/exp/backbone-ablation/final_results.py
Reads per-step evaluations/*/metrics.json (the authoritative record, not W&B):
  paper split   exp/ablation_backbone/final-20261124/backbone-ablation-papersplit-20261122 (job 76194 -> 76337)
  mask control  exp/ablation_backbone/analysis-20261122/piz/<arm> (job 75398) and
                exp/ablation_backbone/final-20261124/backbone-ablation-nomask-20261122 (job 76201 -> 76338)
Selection uses only the validation MMDs (utils.evaluate_metrics.select_checkpoints):
  single    one checkpoint, lowest rank-sum of the four validation MMDs (ties -> earliest)
  released  per-metric validation minimum (optimistic; a different checkpoint per metric)
  final     step 96,000
plus the minimum-validation-NLL step. Writes JSON and PNG into artifacts/reports/ablation-backbone/.
"""
import glob
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from utils.evaluate_metrics import select_checkpoints  # noqa: E402
from plot_partial import INK, MUTED, MMDS, style  # noqa: E402

EXP = ROOT / 'exp' / 'ablation_backbone'
OUT = ROOT / 'artifacts' / 'reports' / 'ablation-backbone'
PAPER = EXP / 'final-20261124' / 'backbone-ablation-papersplit-20261122' / 'source' / 'results'
NOMASK = EXP / 'final-20261124' / 'backbone-ablation-nomask-20261122' / 'source' / 'results'
LOCAL = EXP / 'analysis-20261122' / 'piz'
HIGENM = EXP / 'final-20261129' / 'backbone-ablation-higenm-20261124' / 'source' / 'results'
STATS = [m for m, _ in MMDS]
GENERATION = ['generation/nodes_mean', 'generation/edges_mean', 'generation/communities_mean',
              'generation/within_budget_error_mean', 'generation/within_density_mean',
              'generation/between_density_mean']

COMPARISONS = {
    'paper-split': {
        'title': 'SBM backbone ablation on the released split (train sbm0-159, validation sbm0-39 inside train, '
                 'test sbm160-199), seed 1234',
        'arms': [('graphgps', 'GraphGPS (baseline)', '#2a78d6', '-', PAPER / 'graphgps'),
                 ('grit', 'GRIT', '#eb6834', '-', PAPER / 'grit'),
                 ('gatedgcnplus', 'GatedGCN+', '#1baf7a', '-', PAPER / 'gatedgcnplus')],
    },
    'mask-control': {
        'title': 'SBM mask control on the disjoint split (128/32/40), seed 1234: GraphGPS without the '
                 'community attention mask vs the three arms of job 75398',
        'arms': [('graphgps', 'GraphGPS (baseline)', '#2a78d6', '-', LOCAL / 'graphgps'),
                 ('grit', 'GRIT', '#eb6834', '-', LOCAL / 'grit'),
                 ('gatedgcnplus', 'GatedGCN+', '#1baf7a', '-', LOCAL / 'gatedgcnplus'),
                 ('graphgps_nomask', 'GraphGPS, no mask', '#8a3fd1', 'dash', NOMASK / 'graphgps_nomask')],
    },
    'higen-m': {
        'title': 'SBM HiGen vs HiGen-m (multinomial leaves) on the disjoint split (128/32/40), GraphGPS backbone, '
                 'seed 1234, identical data stream (job 76478 vs 75398)',
        'arms': [('graphgps', 'HiGen (Bernoulli leaves)', '#2a78d6', '-', LOCAL / 'graphgps'),
                 ('higen_m', 'HiGen-m (multinomial leaves)', '#c2410c', 'dash', HIGENM / 'higen_m')],
    },
}


def load(folder):
    rows = {}
    for path in glob.glob(str(folder / 'evaluations' / 'step_*' / 'metrics.json')):
        metrics = json.load(open(path))
        rows[metrics['optimizer_step']] = metrics['scalars']
    return [rows[s] | {'step': s} for s in sorted(rows)]


def select(rows):
    out = {'out_dev': {}, 'out_test': {}}
    for r in rows:
        out['out_dev'][r['step']] = {m: r[f'validation/mmd_{m}_x1000'] for m in STATS}
        out['out_test'][r['step']] = {m: r[f'test/mmd_{m}_x1000'] for m in STATS}
    chosen = select_checkpoints(out, STATS)
    by_step = {r['step']: r for r in rows}

    def extra(step):
        r = by_step[step]
        return {'validation_nll': r['validation/nll'],
                'test_std_x1000': {m: r[f'test/mmd_{m}_std_x1000'] for m in STATS},
                'generation': {k.split('/')[1]: r[k] for k in GENERATION if k in r}}

    nll_step = min(rows, key=lambda r: (r['validation/nll'], r['step']))['step']
    result = {'evaluated_steps': len(chosen['epochs']),
              'single': chosen['single'] | extra(chosen['single']['epoch']),
              'final': chosen['final'] | extra(chosen['final']['epoch']),
              'released': chosen['released'],
              'min_validation_nll': {'epoch': nll_step,
                                     'test': {m: by_step[nll_step][f'test/mmd_{m}_x1000'] for m in STATS}}
                                    | extra(nll_step)}
    result['released_mean_test'] = float(np.mean([v['test'] for v in chosen['released'].values()]))
    return result


def plot(name, spec, rows, chosen):
    fig, axes = plt.subplots(3, 4, figsize=(16, 10.5), constrained_layout=True)
    dashes = {'-': '-', 'dash': (0, (4, 2))}
    top = [('validation/nll', 'Validation NLL'),
           ('validation/level_0/community_nll', 'Validation NLL: coarse level'),
           ('validation/leaf_community_nll', 'Validation NLL: within-community edges'),
           ('generation/nodes_mean', 'Mean nodes per generated graph')]
    for ax, (key, title) in zip(axes[0], top):
        for arm, label, color, ls, _ in spec['arms']:
            x = [r['step'] for r in rows[arm]]
            ax.plot(x, [r[key] for r in rows[arm]], color=color, linestyle=dashes[ls], linewidth=1.8, label=label)
        style(ax, title)
    axes[0, 0].legend(frameon=False, fontsize=8)
    for row, split in ((1, 'validation'), (2, 'test')):
        for col, (metric, label_metric) in enumerate(MMDS):
            ax = axes[row, col]
            for arm, label, color, ls, _ in spec['arms']:
                x = np.array([r['step'] for r in rows[arm]])
                y = np.array([r[f'{split}/mmd_{metric}_x1000'] for r in rows[arm]])
                s = np.array([r[f'{split}/mmd_{metric}_std_x1000'] for r in rows[arm]])
                ax.fill_between(x, y - s, y + s, color=color, alpha=0.10, linewidth=0)
                ax.plot(x, y, color=color, linestyle=dashes[ls], linewidth=1.6)
                step = chosen[arm]['single']['epoch']
                ax.plot([step], [y[list(x).index(step)]], marker='*', markersize=13, color=color,
                        markeredgecolor='white', markeredgewidth=1.0, zorder=5)
            style(ax, f'{split.capitalize()} MMD {label_metric} x1000')
    for ax in axes[2]:
        ax.set_xlabel('optimizer step', fontsize=9, color=MUTED)
    fig.suptitle(spec['title'] + '\nlower is better; band = std over 3 sampling seeds; '
                 'star = checkpoint chosen by validation MMD rank-sum', fontsize=11, color=INK)
    dst = OUT / f'{name}-dynamics-final.png'
    fig.savefig(dst, dpi=120, facecolor='white')
    print('WROTE', dst)


def main():
    for name, spec in COMPARISONS.items():
        rows = {arm: load(folder) for arm, _, _, _, folder in spec['arms']}
        for arm, r in rows.items():
            steps = [x['step'] for x in r]
            assert steps == list(range(3200, 96001, 3200)), (name, arm, steps[:3], len(steps))
        chosen = {arm: select(r) for arm, r in rows.items()}
        dst = OUT / f'checkpoint-selection-{name}.json'
        dst.write_text(json.dumps(chosen, indent=2) + '\n')
        print('WROTE', dst)
        plot(name, spec, rows, chosen)
        for arm, c in chosen.items():
            fmt = lambda d: ' '.join(f'{m}={d[m]:.2f}' for m in STATS)  # noqa: E731
            print(f"{name:12s} {arm:16s} single@{c['single']['epoch']:>6} {fmt(c['single']['test'])} | "
                  f"final {fmt(c['final']['test'])} | nll@{c['min_validation_nll']['epoch']}")


if __name__ == '__main__':
    main()
