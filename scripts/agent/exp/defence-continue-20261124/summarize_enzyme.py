"""Summarise the Enzyme test evaluation (run locally from the repository root on the downloaded results).

Usage: python summarize_enzyme.py RESULTS_DIR OUTPUT_DIR
Reads enzyme-{control,penalty}.json and real_vs_real.json written by enzyme_test_eval.py (job 76477).
Writes summary.json and enzyme-test-dynamics.png into OUTPUT_DIR and prints the tables.
"""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

EMD = ('degree', 'clustering', 'orbits', 'spectral')
PAPER = {'HiGen': {'degree': 0.012, 'clustering': 0.038, 'orbits': 7.2e-4},
         'HiGen-m': {'degree': 0.027, 'clustering': 0.157, 'orbits': 1.2e-3},
         'Training set (paper Table 6)': {'degree': 0.0011, 'clustering': 0.0025, 'orbits': 3.7e-4}}
ARMS = {'control': ('Control (original objective)', '#2a78d6'),
        'penalty': ('Penalty (usage + entropy)', '#eb6834')}
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'


def main(results, output):
    results, output = Path(results), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    floor = json.loads((results / 'real_vs_real.json').read_text())
    train_rows = [r['test_emd'] for kind, r in floor if kind == 'train']
    validation_row = [r['test_emd'] for kind, r in floor if kind == 'validation'][0]
    reference = {m: {'mean': float(np.mean([r[m] for r in train_rows])),
                     'q2.5': float(np.quantile([r[m] for r in train_rows], .025)),
                     'q97.5': float(np.quantile([r[m] for r in train_rows], .975)),
                     'validation_vs_test': validation_row[m]} for m in EMD}
    summary = {'real_vs_real': reference, 'paper': PAPER, 'arms': {}}
    print('Real vs real (90 training graphs vs 112 test), mean [2.5%, 97.5%]:')
    for m in EMD:
        r = reference[m]
        print(f"  {m:10s} {r['mean']:.4f} [{r['q2.5']:.4f}, {r['q97.5']:.4f}]  validation-vs-test {r['validation_vs_test']:.4f}")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for arm, (label, color) in ARMS.items():
        data = json.loads((results / f'enzyme-{arm}.json').read_text())
        steps = sorted(int(s) for s in data['steps'])
        table = {int(s): v for s, v in data['steps'].items()}
        selection = data['selection']
        rules = {rule: selection[rule] for rule in ('single_emd', 'single_tv', 'final', 'min_validation_nll')}
        arm_summary = {'selection': selection, 'rules': {}}
        print(f'\n{label}: test Gaussian EMD (mean ± std over 3 sampling seeds), ratio to real-vs-real mean')
        for rule, step in rules.items():
            row = table[step]
            arm_summary['rules'][rule] = {'step': step, 'test_emd': row['test_emd'], 'test_emd_std': row['test_emd_std'],
                                          'ratio_to_reference': {m: row['test_emd'][m] / reference[m]['mean'] for m in EMD},
                                          'validation_nll': row['validation_nll']}
            print(f'  {rule:18s} step {step:6d}: ' + '  '.join(
                f"{m[:5]} {row['test_emd'][m]:.4f}±{row['test_emd_std'][m]:.4f} (x{row['test_emd'][m] / reference[m]['mean']:.0f})"
                for m in EMD))
        released = selection['released_emd_test']
        arm_summary['released'] = {'steps': selection['released_emd'], 'test_emd': released}
        print('  released (per-metric best validation step): ' + '  '.join(
            f"{m[:5]} {released[m]:.4f}@{selection['released_emd'][m]}" for m in EMD))
        best = {m: min(table[s]['test_emd'][m] for s in steps) for m in EMD}
        arm_summary['best_test_over_all_steps'] = best
        print('  best test value over all 40 steps (test-selected, for scale only): ' +
              '  '.join(f'{m[:5]} {best[m]:.4f}' for m in EMD))
        summary['arms'][arm] = arm_summary
        for ax, m in zip(axes.flat, EMD):
            y = np.array([table[s]['test_emd'][m] for s in steps])
            sd = np.array([table[s]['test_emd_std'][m] for s in steps])
            ax.fill_between(steps, y - sd, y + sd, color=color, alpha=.12, linewidth=0)
            ax.plot(steps, y, color=color, linewidth=1.8, label=label)
            ax.plot(steps, [table[s]['validation_emd'][m] for s in steps], color=color, linewidth=1, linestyle=':')
            s = rules['single_emd']
            ax.plot([s], [table[s]['test_emd'][m]], marker='*', markersize=13, color=color, markeredgecolor='white')
        ax = axes.flat[4]
        ax.plot(steps, [table[s]['validation_nll'] for s in steps], color=color, linewidth=1.8)
        ax = axes.flat[5]
        ax.plot(steps, [table[s]['test_tv_x1000']['degree'] for s in steps], color=color, linewidth=1.8)
    for ax, m in zip(axes.flat, EMD):
        r = reference[m]
        ax.axhspan(r['q2.5'], r['q97.5'], color=MUTED, alpha=.18, linewidth=0)
        ax.axhline(r['mean'], color=MUTED, linewidth=1, linestyle='--')
        if m in PAPER['HiGen']:
            ax.axhline(PAPER['HiGen'][m], color=INK, linewidth=1, linestyle='-.')
        ax.set_yscale('log')
        ax.set_title(f'Test Gaussian EMD: {m} (log scale)', loc='left', fontsize=10, color=INK)
    axes.flat[0].legend(frameon=False, fontsize=8)
    axes.flat[4].set_title('Validation NLL', loc='left', fontsize=10, color=INK)
    axes.flat[5].set_title('Test TV MMD degree x1000', loc='left', fontsize=10, color=INK)
    for ax in axes.flat:
        ax.grid(True, color=GRID, linewidth=.8)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.set_xlabel('optimizer step', fontsize=8, color=MUTED)
    fig.suptitle('Enzyme defence runs (1,000 epochs, seed 1234): test scores from saved samples. '
                 'Solid = test, dotted = validation, star = single_emd checkpoint;\n'
                 'grey band = real-vs-real 95% range (dashed = mean); dash-dot = paper HiGen (Table 1)',
                 fontsize=10, color=INK)
    fig.savefig(output / 'enzyme-test-dynamics.png', dpi=120, facecolor='white')
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('\nWROTE', output / 'summary.json', output / 'enzyme-test-dynamics.png')


if __name__ == '__main__':
    main(*sys.argv[1:3])
