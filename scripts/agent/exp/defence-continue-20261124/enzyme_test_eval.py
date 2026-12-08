"""Test-set evaluation of the finished Enzyme defence runs from their saved samples (CPU only, Piz).

The Enzyme runs (defence-20261114, arms control and penalty, 45,000 updates = 1,000 epochs) generated
3 seeds x 90 graphs at each of their 40 evaluations and scored them only against validation. This script
scores those same saved samples against the 113 held-out test graphs. No model is loaded and nothing is
generated, so no checkpoint is needed (most intermediate checkpoints were deleted on 2026-11-23).

Metrics (identical functions to the training-time evaluation in run_study.py):
  Gaussian EMD: degree, clustering, spectral; Gaussian kernel on 4-orbit counts (utils.eval_helper,
  kernel='gaussian_emd'). The paper reports Enzyme with this kernel (Deg., Clus., Orbit; no spectral).
  TV-kernel biased MMD (utils.sbm_monitor.MMDReference), as in every other experiment here.
Selection uses validation values only:
  single_emd  lowest rank-sum of validation Gaussian-EMD degree, clustering and orbit (paper's columns)
  single_tv   lowest rank-sum of the four validation TV MMDs (rule used for the other runs)
  released    per-metric validation minimum; final = last step.
Reference: real-vs-real, random 90-graph subsets of the training graphs and the 90 validation graphs vs test.
With --wandb the summary is attached to the existing training runs (resume='must'); no new runs.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import lzma
from pathlib import Path
import pickle
import sys
import time

import numpy as np

ENZYME = Path('/home/zhuraa/projects/GDL-HiGen/exp/defence-20261114/source/results/enzyme')
ARMS = ('control', 'penalty')
EMD = ('degree', 'clustering', 'orbits', 'spectral')
PAPER_EMD = ('degree', 'clustering', 'orbits')
PER_SEED = 90
STATE = {}


def emd_scores(reference, graphs):
    from utils.eval_helper import clustering_stats, degree_stats, orbit_stats_all, spectral_stats
    return {'degree': float(degree_stats(reference, graphs, is_parallel=False, kernel='gaussian_emd')),
            'clustering': float(clustering_stats(reference, graphs, is_parallel=False, kernel='gaussian_emd')),
            'orbits': float(orbit_stats_all(reference, graphs, kernel='gaussian_emd')),
            'spectral': float(spectral_stats(reference, graphs, is_parallel=False, kernel='gaussian_emd'))}


def changed(graph, simple):
    return graph.number_of_edges() != simple.number_of_edges() or type(graph) is not type(simple)


def init(test_files, dev_files):
    from utils.eval_helper import simple_graph
    from utils.sbm_monitor import MMDReference, graphs_from_files
    raw_test, raw_dev = graphs_from_files(test_files), graphs_from_files(dev_files)
    STATE['test'] = [simple_graph(g) for g in raw_test]
    STATE['dev'] = [simple_graph(g) for g in raw_dev]
    STATE['dev_raw'] = raw_dev
    STATE['reference_changed'] = sum(changed(a, b) for a, b in zip(raw_test + raw_dev, STATE['test'] + STATE['dev']))
    STATE['tv'] = MMDReference(STATE['test'])


def score_step(task):
    from utils.eval_helper import simple_graph
    from utils.sbm_monitor import graph_features
    arm, step, check_validation = task
    folder = ENZYME / arm / 'evaluations' / f'step_{step:09d}'
    with lzma.open(folder / 'generated_graphs.pickle.xz', 'rb') as handle:
        raw = [h[-1] for h in pickle.load(handle)]
    generated = [simple_graph(g) for g in raw]
    assert len(generated) == 3 * PER_SEED, (arm, step, len(generated))
    rows = []
    for offset in range(0, len(generated), PER_SEED):
        graphs = generated[offset:offset + PER_SEED]
        row = {'test_emd': emd_scores(STATE['test'], graphs),
               'test_tv': STATE['tv'].compare(graph_features(graphs))[0],
               'generated_changed_by_simple_graph': sum(changed(a, b) for a, b in zip(raw[offset:offset + PER_SEED], graphs))}
        if check_validation:
            # The training-time evaluation (defence-20261114 source) scored raw graphs; repeat that path exactly.
            row['validation_emd_recomputed'] = emd_scores(STATE['dev_raw'], raw[offset:offset + PER_SEED])
        rows.append(row)
    return arm, step, rows, STATE['reference_changed']


def floor_task(task):
    from utils.sbm_monitor import graph_features
    kind, indices = task
    graphs = STATE['dev'] if kind == 'validation' else [STATE['train'][i] for i in indices]
    return kind, {'test_emd': emd_scores(STATE['test'], graphs), 'test_tv': STATE['tv'].compare(graph_features(graphs))[0]}


def init_floor(test_files, dev_files, train_files):
    from utils.eval_helper import simple_graph
    from utils.sbm_monitor import graphs_from_files
    init(test_files, dev_files)
    STATE['train'] = [simple_graph(g) for g in graphs_from_files(train_files)]


def split_files(arm, workdir):
    """Rebuild the run's split exactly as run_study.py did (same training.yaml, sorted file lists)."""
    from higen_runner import HiGeN_Runner
    from utils.arg_helper import get_config
    config = get_config(str(ENZYME / arm / 'training.yaml'), exp_dir=str(workdir / arm), tag='test-eval', gpu=-1)
    runner = HiGeN_Runner(config)
    files = {tag: sorted(getattr(runner, f'file_names_{tag}')) for tag in ('train', 'dev', 'test')}
    manifest = json.loads((ENZYME / arm / 'data_manifest.json').read_text())
    hashes = {str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files['train'] + files['dev']}
    assert hashes == manifest, f'{arm}: train/validation files differ from the training run'
    files['test_sha256'] = hashlib.sha256(''.join(
        hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files['test']).encode()).hexdigest()
    return files


def rank_sum(values):
    from scipy.stats import rankdata
    return np.sum([rankdata(v, method='min') for v in values], axis=0)


def summarize(arm, per_step):
    steps = sorted(per_step)
    validation = {s: json.loads((ENZYME / arm / 'evaluations' / f'step_{s:09d}' / 'emd_metrics.json').read_text())
                  for s in steps}
    metrics = {s: json.loads((ENZYME / arm / 'evaluations' / f'step_{s:09d}' / 'metrics.json').read_text())['scalars']
               for s in steps}
    mean = lambda rows, key, m: float(np.mean([r[key][m] for r in rows]))  # noqa: E731
    table = {}
    for s in steps:
        table[s] = {'validation_emd': {m: float(np.mean([r[m] for r in validation[s]])) for m in EMD},
                    'validation_tv_x1000': {m: metrics[s][f'validation/mmd_{m}_x1000'] for m in
                                            ('degree', 'clustering', '4orbits', 'spectral')},
                    'validation_nll': metrics[s]['validation/nll'],
                    'test_emd': {m: mean(per_step[s], 'test_emd', m) for m in EMD},
                    'test_emd_std': {m: float(np.std([r['test_emd'][m] for r in per_step[s]], ddof=1)) for m in EMD},
                    'test_tv_x1000': {m.replace('mmd_', ''): 1000 * mean(per_step[s], 'test_tv', m)
                                      for m in per_step[s][0]['test_tv']}}
    emd_rank = rank_sum([[table[s]['validation_emd'][m] for s in steps] for m in PAPER_EMD])
    tv_rank = rank_sum([[table[s]['validation_tv_x1000'][m] for s in steps]
                        for m in ('degree', 'clustering', '4orbits', 'spectral')])
    pick = lambda ranks: steps[int(np.argmin(ranks))]  # noqa: E731
    released = {m: steps[int(np.argmin([table[s]['validation_emd'][m] for s in steps]))] for m in EMD}
    selection = {'single_emd': pick(emd_rank), 'single_tv': pick(tv_rank), 'final': steps[-1],
                 'min_validation_nll': min(steps, key=lambda s: (table[s]['validation_nll'], s)),
                 'released_emd': released,
                 'released_emd_test': {m: table[released[m]]['test_emd'][m] for m in EMD}}
    return {'steps': table, 'selection': selection}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--floor-subsets', type=int, default=20)
    parser.add_argument('--wandb', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='final step only, for a pipeline check (no W&B)')
    args = parser.parse_args()
    assert not (args.smoke and args.wandb)
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    files = {arm: split_files(arm, args.output / 'work') for arm in ARMS}
    assert files['control']['test'] == files['penalty']['test']
    test_files, dev_files, train_files = files['control']['test'], files['control']['dev'], files['control']['train']
    print('SPLIT', {k: len(v) for k, v in files['control'].items() if isinstance(v, list)},
          'test_sha256', files['control']['test_sha256'], flush=True)
    rng = np.random.default_rng(2026)
    floor_tasks = [('validation', None)] + [('train', rng.choice(len(train_files), PER_SEED, replace=False).tolist())
                                           for _ in range(args.floor_subsets)]
    with ProcessPoolExecutor(args.workers, initializer=init_floor, initargs=(test_files, dev_files, train_files)) as pool:
        floor = list(pool.map(floor_task, floor_tasks))
    (args.output / 'real_vs_real.json').write_text(json.dumps(floor, indent=1))
    train_rows = [r for k, r in floor if k == 'train']
    print('FLOOR train-subset mean EMD', {m: round(float(np.mean([r['test_emd'][m] for r in train_rows])), 5)
                                          for m in EMD}, flush=True)
    tasks = []
    for arm in ARMS:
        steps = sorted(int(p.name.split('_')[1]) for p in (ENZYME / arm / 'evaluations').glob('step_*')
                       if (p / 'generated_graphs.pickle.xz').exists() and '.' not in p.name)
        assert len(steps) == 40, (arm, len(steps))
        if args.smoke:
            steps = steps[-1:]
        tasks += [(arm, s, s == steps[-1]) for s in steps]
    results = {arm: {} for arm in ARMS}
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(test_files, dev_files)) as pool:
        for arm, step, rows, reference_changed in pool.map(score_step, tasks):
            results[arm][step] = rows
            STATE['reference_changed'] = reference_changed
            print('SCORED', arm, step, {m: round(float(np.mean([r['test_emd'][m] for r in rows])), 5) for m in EMD},
                  flush=True)
    for arm in ARMS:
        last = max(results[arm])
        saved = json.loads((ENZYME / arm / 'evaluations' / f'step_{last:09d}' / 'emd_metrics.json').read_text())
        diff = max(abs(r['validation_emd_recomputed'][m] - s[m]) for r, s in zip(results[arm][last], saved) for m in EMD)
        consistent = diff < 1e-9
        print('VALIDATION_RECOMPUTE', arm, 'max_abs_diff', diff, 'OK' if consistent else 'MISMATCH', flush=True)
        summary = summarize(arm, results[arm])
        summary.update(per_step_rows={str(k): v for k, v in results[arm].items()}, split_test_sha256=files[arm]['test_sha256'],
                       validation_recompute_max_abs_diff=diff,
                       reference_graphs_changed_by_simple_graph=STATE.get('reference_changed'))
        path = args.output / f'enzyme-{arm}.json'
        path.write_text(json.dumps(summary, indent=1))
        sel = summary['selection']
        print('SELECTED', arm, {k: v for k, v in sel.items() if not k.startswith('released')}, flush=True)
        for rule in ('single_emd', 'single_tv', 'final'):
            print('TEST', arm, rule, sel[rule], summary['steps'][sel[rule]]['test_emd'], flush=True)
        if args.wandb and not consistent:
            print('WANDB_SKIPPED', arm, 'validation recompute mismatch; inspect before attaching', flush=True)
        if args.wandb and consistent:
            import wandb
            run_id = json.loads((ENZYME / arm / 'wandb.json').read_text())['run_id']
            run = wandb.init(id=run_id, resume='must')
            for rule in ('single_emd', 'single_tv', 'final'):
                step = sel[rule]
                values = summary['steps'][step]
                run.summary.update({f'test_eval/{rule}_step': step,
                                    **{f'test_eval/{rule}/emd_{m}': values['test_emd'][m] for m in EMD},
                                    **{f'test_eval/{rule}/emd_{m}_std': values['test_emd_std'][m] for m in EMD},
                                    **{f'test_eval/{rule}/mmd_{m}_x1000': v for m, v in values['test_tv_x1000'].items()}})
            run.summary.update({f'test_eval/released_emd/{m}': v for m, v in sel['released_emd_test'].items()})
            run.save(str(path.resolve()), base_path=str(args.output.resolve()), policy='now')
            run.finish()
            print('WANDB_ATTACHED', arm, run_id, flush=True)
    print('ENZYME_TEST_EVAL_COMPLETE', f'{time.monotonic() - started:.0f}s', flush=True)


if __name__ == '__main__':
    main()
