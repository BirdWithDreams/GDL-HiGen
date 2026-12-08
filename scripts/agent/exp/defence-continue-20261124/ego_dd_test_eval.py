"""Test-set evaluation of Ego2 and DD2 (Protein) from their saved evaluation samples (CPU only, Piz).

Scores all existing saved evaluation sample archives (generated_graphs.pickle.xz) for Ego2/control
and DD2/control against their held-out test sets:
  - Protein (DD2): TV-kernel biased MMD x1000 (degree, clustering, 4orbits, spectral), matching Table 1.
    Also computes Gaussian-EMD for completeness.
  - Ego (Ego2): Gaussian-EMD (degree, clustering, orbits, spectral) matching Table 1 / Table 10,
    plus TV-kernel biased MMD x1000 (matching Table 9).
Selects checkpoints on validation only (single_tv, single_emd, released, min_validation_nll, and latest/final).
Also computes 20 real-vs-real reference draws (dev-sized random training subsets vs test).
Does not mutate any training files or W&B runs.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import lzma
from pathlib import Path
import pickle
import time

import numpy as np

BASE = Path('/home/zhuraa/projects/GDL-HiGen/exp/defence-baselines-20261115/source/results')
EMD_KEYS = ('degree', 'clustering', 'orbits', 'spectral')
TV_KEYS = ('degree', 'clustering', '4orbits', 'spectral')
STATE = {}


def emd_scores(reference, graphs):
    from utils.eval_helper import clustering_stats, degree_stats, orbit_stats_all, spectral_stats
    return {
        'degree': float(degree_stats(reference, graphs, is_parallel=False, kernel='gaussian_emd')),
        'clustering': float(clustering_stats(reference, graphs, is_parallel=False, kernel='gaussian_emd')),
        'orbits': float(orbit_stats_all(reference, graphs, kernel='gaussian_emd')),
        'spectral': float(spectral_stats(reference, graphs, is_parallel=False, kernel='gaussian_emd')),
    }


def init_worker(test_files, dev_files, train_files, compute_emd):
    from utils.eval_helper import simple_graph
    from utils.sbm_monitor import MMDReference, graphs_from_files
    raw_test = graphs_from_files(test_files)
    raw_dev = graphs_from_files(dev_files)
    STATE['test'] = [simple_graph(g) for g in raw_test]
    STATE['dev'] = [simple_graph(g) for g in raw_dev]
    STATE['train'] = [simple_graph(g) for g in graphs_from_files(train_files)] if train_files else []
    STATE['tv'] = MMDReference(STATE['test'])
    STATE['compute_emd'] = compute_emd


def score_step_task(task):
    from utils.eval_helper import simple_graph
    from utils.sbm_monitor import graph_features
    case, step, per_seed = task
    folder = BASE / case / 'control' / 'evaluations' / f'step_{step:09d}'
    with lzma.open(folder / 'generated_graphs.pickle.xz', 'rb') as handle:
        raw = [h[-1] for h in pickle.load(handle)]
    generated = [simple_graph(g) for g in raw]
    assert len(generated) == 3 * per_seed, (case, step, len(generated), per_seed)
    rows = []
    for offset in range(0, len(generated), per_seed):
        graphs = generated[offset:offset + per_seed]
        row = {'test_tv': STATE['tv'].compare(graph_features(graphs))[0]}
        if STATE['compute_emd']:
            row['test_emd'] = emd_scores(STATE['test'], graphs)
        rows.append(row)
    return step, rows


def floor_task(task):
    from utils.sbm_monitor import graph_features
    kind, indices = task
    graphs = STATE['dev'] if kind == 'validation' else [STATE['train'][i] for i in indices]
    out = {'test_tv': STATE['tv'].compare(graph_features(graphs))[0]}
    if STATE['compute_emd']:
        out['test_emd'] = emd_scores(STATE['test'], graphs)
    return kind, out


def split_files(case, workdir):
    from higen_runner import HiGeN_Runner
    from utils.arg_helper import get_config
    case_dir = BASE / case / 'control'
    config = get_config(str(case_dir / 'training.yaml'), exp_dir=str(workdir / case), tag='test-eval', gpu=-1)
    runner = HiGeN_Runner(config)
    files = {tag: sorted(getattr(runner, f'file_names_{tag}')) for tag in ('train', 'dev', 'test')}
    manifest = json.loads((case_dir / 'data_manifest.json').read_text())
    hashes = {str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files['train'] + files['dev']}
    assert hashes == manifest, f'{case}: train/dev files differ from data_manifest.json'
    return files


def rank_sum(values):
    from scipy.stats import rankdata
    return np.sum([rankdata(v, method='min') for v in values], axis=0)


def evaluate_case(case, output_dir, workers, floor_subsets, compute_emd, max_steps=None):
    started = time.monotonic()
    case_dir = BASE / case / 'control'
    files = split_files(case, output_dir / 'work')
    test_files, dev_files, train_files = files['test'], files['dev'], files['train']
    per_seed = len(dev_files)
    print(f'=== {case}: train={len(train_files)} dev={len(dev_files)} test={len(test_files)} ===', flush=True)

    eval_root = case_dir / 'evaluations'
    all_steps = sorted(
        int(p.name.split('_')[1]) for p in eval_root.glob('step_*')
        if (p / 'generated_graphs.pickle.xz').exists() and (p / 'metrics.json').exists() and '.' not in p.name
    )
    if max_steps and len(all_steps) > max_steps:
        # Always include the best validation steps + evenly spaced steps + latest
        metrics_map = {s: json.loads((eval_root / f'step_{s:09d}' / 'metrics.json').read_text())['scalars'] for s in all_steps}
        tv_ranks = rank_sum([[metrics_map[s][f'validation/mmd_{m}_x1000'] for s in all_steps] for m in TV_KEYS])
        best_tv_step = all_steps[int(np.argmin(tv_ranks))]
        min_nll_step = min(all_steps, key=lambda s: metrics_map[s]['validation/nll'])
        must = {all_steps[0], all_steps[-1], best_tv_step, min_nll_step}
        for m in TV_KEYS:
            must.add(all_steps[int(np.argmin([metrics_map[s][f'validation/mmd_{m}_x1000'] for s in all_steps]))])
        if (eval_root / f'step_{all_steps[0]:09d}' / 'emd_metrics.json').exists():
            emd_map = {s: json.loads((eval_root / f'step_{s:09d}' / 'emd_metrics.json').read_text()) for s in all_steps}
            emd_ranks = rank_sum([[float(np.mean([r[m] for r in emd_map[s]])) for s in all_steps] for m in ('degree', 'clustering', 'orbits')])
            must.add(all_steps[int(np.argmin(emd_ranks))])
            for m in EMD_KEYS:
                must.add(all_steps[int(np.argmin([float(np.mean([r[m] for r in emd_map[s]])) for s in all_steps]))])
        stride = max(1, len(all_steps) // max_steps)
        chosen = sorted(must | set(all_steps[::stride]))
        steps = chosen
    else:
        steps = all_steps
    print(f'{case}: scoring {len(steps)} of {len(all_steps)} completed evaluations (latest={all_steps[-1]})', flush=True)

    rng = np.random.default_rng(2026)
    floor_tasks = [('validation', None)] + [
        ('train', rng.choice(len(train_files), per_seed, replace=False).tolist())
        for _ in range(floor_subsets)
    ]
    with ProcessPoolExecutor(workers, initializer=init_worker,
                             initargs=(test_files, dev_files, train_files, compute_emd)) as pool:
        floor_rows = list(pool.map(floor_task, floor_tasks))
        step_tasks = [(case, s, per_seed) for s in steps]
        per_step = {}
        for s, rows in pool.map(score_step_task, step_tasks):
            per_step[s] = rows
            tv_str = {k: round(1000 * float(np.mean([r['test_tv'][k] for r in rows])), 2) for k in rows[0]['test_tv']}
            print(f'SCORED {case} step={s}: TV_x1000={tv_str}', flush=True)

    train_floor = [r for k, r in floor_rows if k == 'train']
    floor_summary = {
        'tv_x1000': {
            m.replace('mmd_', ''): {
                'mean': 1000.0 * float(np.mean([r['test_tv'][m] for r in train_floor])),
                'q2.5': 1000.0 * float(np.quantile([r['test_tv'][m] for r in train_floor], 0.025)),
                'q97.5': 1000.0 * float(np.quantile([r['test_tv'][m] for r in train_floor], 0.975)),
            } for m in train_floor[0]['test_tv']
        }
    }
    if compute_emd:
        floor_summary['emd'] = {
            m: {
                'mean': float(np.mean([r['test_emd'][m] for r in train_floor])),
                'q2.5': float(np.quantile([r['test_emd'][m] for r in train_floor], 0.025)),
                'q97.5': float(np.quantile([r['test_emd'][m] for r in train_floor], 0.975)),
            } for m in EMD_KEYS
        }

    table = {}
    for s in steps:
        m_scalars = json.loads((eval_root / f'step_{s:09d}' / 'metrics.json').read_text())['scalars']
        entry = {
            'validation_tv_x1000': {m: m_scalars[f'validation/mmd_{m}_x1000'] for m in TV_KEYS},
            'validation_nll': m_scalars['validation/nll'],
            'test_tv_x1000': {
                m.replace('mmd_', ''): 1000.0 * float(np.mean([r['test_tv'][m] for r in per_step[s]]))
                for m in per_step[s][0]['test_tv']
            },
            'test_tv_std_x1000': {
                m.replace('mmd_', ''): 1000.0 * float(np.std([r['test_tv'][m] for r in per_step[s]], ddof=1))
                for m in per_step[s][0]['test_tv']
            },
        }
        emd_file = eval_root / f'step_{s:09d}' / 'emd_metrics.json'
        if emd_file.exists():
            v_emd = json.loads(emd_file.read_text())
            entry['validation_emd'] = {m: float(np.mean([r[m] for r in v_emd])) for m in EMD_KEYS}
        if compute_emd:
            entry['test_emd'] = {m: float(np.mean([r['test_emd'][m] for r in per_step[s]])) for m in EMD_KEYS}
            entry['test_emd_std'] = {m: float(np.std([r['test_emd'][m] for r in per_step[s]], ddof=1)) for m in EMD_KEYS}
        table[s] = entry

    tv_rank = rank_sum([[table[s]['validation_tv_x1000'][m] for s in steps] for m in TV_KEYS])
    pick = lambda ranks: steps[int(np.argmin(ranks))]
    released_tv = {m: steps[int(np.argmin([table[s]['validation_tv_x1000'][m] for s in steps]))] for m in TV_KEYS}
    selection = {
        'single_tv': pick(tv_rank),
        'latest': steps[-1],
        'min_validation_nll': min(steps, key=lambda s: (table[s]['validation_nll'], s)),
        'released_tv_steps': released_tv,
        'released_tv_test_x1000': {m: table[released_tv[m]]['test_tv_x1000'][m] for m in TV_KEYS},
    }
    if compute_emd and 'validation_emd' in table[steps[0]]:
        emd_rank = rank_sum([[table[s]['validation_emd'][m] for s in steps] for m in ('degree', 'clustering', 'orbits')])
        released_emd = {m: steps[int(np.argmin([table[s]['validation_emd'][m] for s in steps]))] for m in EMD_KEYS}
        selection['single_emd'] = pick(emd_rank)
        selection['released_emd_steps'] = released_emd
        selection['released_emd_test'] = {m: table[released_emd[m]]['test_emd'][m] for m in EMD_KEYS}

    out = {
        'case': case,
        'total_completed_evals': len(all_steps),
        'scored_evals': len(steps),
        'latest_step': all_steps[-1],
        'seconds': round(time.monotonic() - started, 1),
        'real_vs_real': floor_summary,
        'selection': selection,
        'selected_rows': {
            rule: {'step': selection[rule], **table[selection[rule]]}
            for rule in ('single_tv', 'single_emd', 'min_validation_nll', 'latest')
            if rule in selection
        },
        'steps': {str(k): v for k, v in table.items()},
    }
    out_file = output_dir / f'{case}-test-summary.json'
    out_file.write_text(json.dumps(out, indent=2))
    print(f'DONE {case} ({out["seconds"]}s) -> {out_file}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--floor-subsets', type=int, default=20)
    parser.add_argument('--max-steps', type=int, default=25)
    parser.add_argument('--cases', nargs='+', default=['DD2', 'Ego2'])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for case in args.cases:
        # For DD2 (Protein), paper Table 1 uses TV MMD (very fast!). For Ego2, paper Table 1 uses EMD + Table 9 uses TV.
        compute_emd = (case == 'Ego2')
        evaluate_case(case, args.output, args.workers, args.floor_subsets, compute_emd, args.max_steps)


if __name__ == '__main__':
    main()
