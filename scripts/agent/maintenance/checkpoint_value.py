"""Read-only: which checkpoints in a deletion list are analysis-relevant (2026-11-23 quota clean-up).

Usage (Piz, GDL-HiGen root): python3 checkpoint_value.py DELETE_LIST OUTPUT_JSON
For every run folder in the list it reads evaluations/step_*/metrics.json (in the run folder, its parent,
or one level below) and finds the validation-selected steps:
  single    lowest rank-sum over the validation MMDs (utils.evaluate_metrics rule, ties -> earliest)
  released  per-metric validation minimum
  min_nll   lowest validation NLL
It also records whether each checkpoint step has saved generated graphs and metrics.
"""
import json
from pathlib import Path
import re
import sys

MMD = re.compile(r'^validation/(mmd_[a-z0-9]+)$')


def rank_min(values):
    order = sorted(values)
    return [order.index(v) + 1 for v in values]


def evaluations(run):
    found = {}
    for base in (run, run.parent, *[p for p in run.iterdir() if p.is_dir()]):
        folder = base / 'evaluations'
        if not folder.is_dir():
            continue
        for step_dir in folder.glob('step_*'):
            if '-partial-' in step_dir.name:
                continue
            m = step_dir / 'metrics.json'
            try:
                step = int(step_dir.name.split('_')[1])
                scalars = json.loads(m.read_text()).get('scalars', {}) if m.exists() else {}
            except (ValueError, json.JSONDecodeError):
                continue
            found.setdefault(step, {'scalars': scalars, 'graphs': (step_dir / 'generated_graphs.pickle.xz').exists(),
                                    'where': str(step_dir)})
    return found


def main(delete_list, output):
    runs = {}
    for line in Path(delete_list).read_text().split():
        path = Path(line)
        runs.setdefault(path.parent, []).append(path)
    report = {}
    for run, files in sorted(runs.items()):
        ev = evaluations(run)
        steps = sorted(s for s, v in ev.items() if any(MMD.match(k) for k in v['scalars']))
        info = {'files': [], 'evaluated_steps': len(ev), 'selection': {}}
        if steps:
            metrics = sorted({MMD.match(k).group(1) for s in steps for k in ev[s]['scalars'] if MMD.match(k)})
            steps = [s for s in steps if all(f'validation/{m}' in ev[s]['scalars'] for m in metrics)]
            ranks = [0] * len(steps)
            released = {}
            for m in metrics:
                vals = [ev[s]['scalars'][f'validation/{m}'] for s in steps]
                for i, r in enumerate(rank_min(vals)):
                    ranks[i] += r
                released[m] = steps[vals.index(min(vals))]
            info['selection'] = {'single': steps[ranks.index(min(ranks))], 'released': released, 'metrics': metrics}
            nll = [(ev[s]['scalars'].get('validation/nll'), s) for s in steps if ev[s]['scalars'].get('validation/nll') is not None]
            if nll:
                info['selection']['min_nll'] = min(nll)[1]
        for f in files:
            m = re.search(r'step_(\d+)', f.name)
            step = int(m.group(1)) if m else None
            info['files'].append({'path': str(f), 'step': step, 'bytes': f.stat().st_size,
                                  'evaluated': step in ev, 'graphs_saved': bool(step in ev and ev[step]['graphs'])})
        report[str(run)] = info
    Path(output).write_text(json.dumps(report, indent=1))
    print('DONE', len(report), 'runs')


if __name__ == '__main__':
    main(*sys.argv[1:3])
