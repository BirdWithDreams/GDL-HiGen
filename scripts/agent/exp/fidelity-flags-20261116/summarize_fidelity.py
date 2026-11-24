"""Summarize released/fixed x generation-variant fidelity runs.

Usage (repo root must be on PYTHONPATH because utils.evaluate_metrics is imported):
    PYTHONPATH=<repo> python summarize_fidelity.py <results_dir> [--out <dir>]
"""
import argparse
import json
from pathlib import Path
import re
import sys

from utils.evaluate_metrics import select_checkpoints

METRICS = ('degree', 'clustering', '4orbits', 'spectral')
SHORT = {'degree': 'deg', 'clustering': 'clust', '4orbits': 'orbit', 'spectral': 'spec'}
STRUCT = ('nodes', 'edges', 'within_density', 'between_density', 'within_budget_error', 'communities')
ARMS = ('released', 'fixed')
VARIANTS = ('released', 'block', 'stop', 'ancestral', 'all')


def load(results):
    data = {}
    for metrics in sorted(Path(results).glob('*/*/evaluations/step_*/metrics.json')):
        directory = metrics.parent
        if '-partial-' in directory.name or not re.fullmatch(r'step_\d+', directory.name):
            continue
        arm, variant = metrics.parents[3].name, metrics.parents[2].name
        try:
            scalars = json.loads(metrics.read_text())['scalars']
        except (ValueError, KeyError, OSError):
            continue
        data.setdefault((arm, variant), {})[int(directory.name.split('_')[1])] = scalars
    return data


def order(keys):
    arms = list(ARMS) + sorted({a for a, _ in keys} - set(ARMS))
    variants = list(VARIANTS) + sorted({v for _, v in keys} - set(VARIANTS))
    return [(a, v) for a in arms for v in variants if (a, v) in keys]


def num(value, digits=2):
    return '-' if value is None else f'{value:.{digits}f}'


def pm(row, key):
    if row is None or key not in row:
        return '-'
    return f'{row[key]:.2f} ± {row.get(key.replace("_x1000", "_std_x1000"), 0.):.2f}'


def table(header, rows):
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join(['---'] * len(header)) + '|']
    lines += ['| ' + ' | '.join(str(c) for c in row) + ' |' for row in rows]
    return '\n'.join(lines)


def select(steps):
    stats = [f'mmd_{m}_x1000' for m in METRICS]
    def pick(split):
        return {s: {f'mmd_{m}_x1000': v[f'{split}/mmd_{m}_x1000'] for m in METRICS
                    if f'{split}/mmd_{m}_x1000' in v} for s, v in steps.items()}
    test = pick('test')
    result = {}
    for protocol, split in (('released', 'overlap_validation'), ('single', 'validation')):
        out = select_checkpoints({'out_dev': pick(split), 'out_test': test}, stats)
        result[protocol] = out[protocol]
        result['final'] = out['final']
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('results_dir', type=Path)
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()
    out = args.out or args.results_dir
    data = load(args.results_dir)
    md, js = ['# Fidelity-flag summary', ''], {'selection': {}, 'per_step': {}}
    if not data:
        md.append('No evaluations found.')
    selections = {}
    for key in order(data):
        arm, variant = key
        steps = data[key]
        md += [f'## {arm} / {variant}: test MMD x1000 per step (mean ± std over sampling seeds)', '']
        md.append(table(['step'] + [SHORT[m] for m in METRICS],
                        [[s] + [pm(steps[s], f'test/mmd_{m}_x1000') for m in METRICS] for s in sorted(steps)]))
        md.append('')
        selections[key] = select(steps)
        js['selection'][f'{arm}/{variant}'] = selections[key]
        js['per_step'][f'{arm}/{variant}'] = {str(s): {k: v for k, v in steps[s].items()
                                                       if '/mmd_' in k or k.startswith('generation/')} for s in steps}
    if selections:
        md += ['## Comparison of test MMD x1000 by selection protocol', '',
               'released: value@step per metric (lowest overlap_validation); single: one step chosen by rank-sum on '
               'disjoint validation; final: last step.', '']
        header = ['arm', 'variant'] + [f'rel {SHORT[m]}' for m in METRICS] + ['single step'] + \
                 [f'single {SHORT[m]}' for m in METRICS] + ['final step'] + [f'final {SHORT[m]}' for m in METRICS]
        rows = []
        for key in order(selections):
            sel = selections[key]
            row = list(key)
            for m in METRICS:
                r = sel['released'].get(f'mmd_{m}_x1000') if sel['released'] else None
                row.append('-' if r is None else f'{r["test"]:.2f}@{r["epoch"]}')
            single, final = sel['single'], sel['final']
            row.append('-' if not single else single['epoch'])
            row += [num(single['test'].get(f'mmd_{m}_x1000')) if single else '-' for m in METRICS]
            row.append('-' if not final else final['epoch'])
            row += [num(final['test'].get(f'mmd_{m}_x1000')) if final else '-' for m in METRICS]
            rows.append(row)
        md += [table(header, rows), '']
    md += ['## Losses per arm per step (generation variant `released`)', '']
    loss_keys = [('train/eval_nll', 'train eval nll'), ('validation/nll', 'val nll'),
                 ('validation/level_0/community_nll', 'val coarse nll'),
                 ('validation/leaf_community_nll', 'val leaf community nll')]
    rows = []
    for arm in ARMS:
        for s in sorted(data.get((arm, 'released'), {})):
            row = data[(arm, 'released')][s]
            rows.append([arm, s] + [num(row.get(k), 4) for k, _ in loss_keys])
    md += [table(['arm', 'step'] + [n for _, n in loss_keys], rows), '']
    md += ['## Generation structure at the final step of each (arm, variant)', '']
    rows = []
    for key in order(data):
        last = max(data[key])
        rows.append([key[0], key[1], last] + [num(data[key][last].get(f'generation/{n}_mean'), 3) for n in STRUCT])
    md += [table(['arm', 'variant', 'step'] + list(STRUCT), rows), '']
    text = '\n'.join(md)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.md').write_text(text, encoding='utf-8')
    (out / 'summary.json').write_text(json.dumps(js, indent=2, default=float), encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
