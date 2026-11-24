"""Read-only diagnostics on saved SBM generations (no training, no generation).

1. Checkpoint-selection emulation: released per-metric validation minimum on a
   validation set that overlaps training, versus one checkpoint chosen on the
   disjoint validation set and scored on test with an independent generated set.
2. Cross-community weight decomposition of generated versus training hierarchies.

Run with a frozen source directory on PYTHONPATH so utils.* resolve; HIGEN_ORCA must be set.
"""
import json, lzma, pickle, sys, glob
from pathlib import Path
import numpy as np
from utils.sbm_monitor import graph_features, kernel, METRICS

BASE = Path('/home/zhuraa/projects/GDL-HiGen')
DATA = BASE/'data/scaling-v1/small/SBM'
OUT = Path(sys.argv[1])
RUNS = {
    'R1-original-lookup': [BASE/'exp/piz/73651/production/R1/R1/evaluations'],
    'corrected-lookup': [BASE/'exp/lookup-pair-4800-20261112/source/results/corrected/evaluations',
                         BASE/'exp/lookup-fixed-96000-20261112/source/results/corrected/evaluations'],
    'R2-weight-decay': [BASE/'exp/piz/73651/production/R2/R2/evaluations'],
    'R5-1280-graphs': [BASE/'exp/piz/73651/production/R5_R9/R5/evaluations'],
}
MIN_STEP = 1280          # ignore near-initialisation checkpoints
NAMES = list(METRICS)


def split_files(tag):
    files = glob.glob(str(DATA/f'model_higen_{tag}_BFSDC_precompute'/'*.p'))
    return sorted(files, key=lambda f: int(Path(f).stem.split('_')[-1]))


def load_hierarchies(files):
    out = []
    for f in files:
        with open(f, 'rb') as h:
            out.append(pickle.load(h)[0].to_networkx(level='all'))
    return out


def mmd(ref, gen):
    res = {}
    for name, sigma in METRICS.items():
        res[name] = 1000*float(kernel(ref[name], ref[name], sigma).mean() + kernel(gen[name], gen[name], sigma).mean()
                               - 2*kernel(ref[name], gen[name], sigma).mean())
    return res


def take(feat, idx):
    return {k: v[idx] for k, v in feat.items()}


def decomp(h):
    coarse, leaf = h
    self_w = sum(d.get('edge_weight', 1) for u, v, d in coarse.edges(data=True) if u == v)
    cross_w = sum(d.get('edge_weight', 1) for u, v, d in coarse.edges(data=True) if u != v)
    part = {n: int(d['part_id_of_node']) for n, d in leaf.nodes(data=True)}
    lw = sum(1 for u, v in leaf.edges() if u != v and part[u] == part[v])
    lc = sum(1 for u, v in leaf.edges() if u != v and part[u] != part[v])
    c = coarse.number_of_nodes()
    pairs = c*(c-1)/2
    linked = sum(1 for u, v in coarse.edges() if u != v)
    sizes = np.bincount(list(part.values()), minlength=c)
    cap_between = (len(leaf)**2 - (sizes**2).sum())/2
    return dict(communities=c, coarse_self=self_w, coarse_cross=cross_w, coarse_total=self_w+cross_w,
                coarse_cross_fraction=cross_w/max(self_w+cross_w, 1), linked_pair_fraction=linked/max(pairs, 1),
                cross_per_linked_pair=cross_w/max(linked, 1), leaf_nodes=len(leaf), leaf_within=lw, leaf_cross=lc,
                leaf_cross_minus_coarse_cross=lc-cross_w, leaf_within_minus_coarse_self=lw-self_w,
                between_density=lc/max(cap_between, 1))


def mean_rows(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def argmin_step(table, steps, column, metric):
    return min(steps, key=lambda t: table[t][column][metric])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train_h, dev_h, test_h = (load_hierarchies(split_files(t)) for t in ('train', 'dev', 'test'))
    print('reference counts', len(train_h), len(dev_h), len(test_h), flush=True)
    f_train = graph_features([h[-1] for h in train_h])
    f_dev = graph_features([h[-1] for h in dev_h])
    f_test = graph_features([h[-1] for h in test_h])
    f_overlap = take(f_train, np.arange(40))          # released rule: validation = first training graphs
    rng = np.random.default_rng(73651)
    floor = [mmd(f_test, take(f_train, rng.choice(len(train_h), 40, replace=False))) for _ in range(200)]
    result = {'real_vs_real_test_floor_mean': mean_rows(floor),
              'real_vs_real_test_floor_p2.5': {k: float(np.percentile([r[k] for r in floor], 2.5)) for k in NAMES},
              'train_structure': mean_rows([decomp(h) for h in train_h]),
              'test_structure': mean_rows([decomp(h) for h in test_h]), 'runs': {}}
    for run, dirs in RUNS.items():
        steps = {}
        for d in dirs:
            for p in sorted(Path(d).glob('step_*/generated_graphs.pickle.xz')):
                step = int(p.parent.name.split('_')[1])
                if step >= MIN_STEP:
                    steps[step] = p
        if not steps:
            print('skip', run, flush=True)
            continue
        table, extra = {}, []
        perm = np.random.default_rng(73651).permutation(96)
        A, B = perm[:40], perm[40:80]
        sub_rng = np.random.default_rng(2026)
        for step, path in sorted(steps.items()):
            with lzma.open(path, 'rb') as h:
                hier = pickle.load(h)
            feat = graph_features([x[-1] for x in hier])
            table[step] = {'A_overlap': mmd(f_overlap, take(feat, A)), 'A_dev': mmd(f_dev, take(feat, A)),
                           'A_test': mmd(f_test, take(feat, A)), 'B_test': mmd(f_test, take(feat, B)),
                           'structure': mean_rows([decomp(x) for x in hier])}
            for _ in range(20):                       # extra correlated candidates, mimicking many snapshots
                idx = sub_rng.choice(96, 40, replace=False)
                extra.append((step, mmd(f_overlap, take(feat, idx)), mmd(f_test, take(feat, idx))))
            print(run, step, {k: round(v, 2) for k, v in table[step]['B_test'].items()}, flush=True)
        S = sorted(table)
        release, testmin, many = {}, {}, {}
        for m in NAMES:
            s = argmin_step(table, S, 'A_overlap', m)
            release[m] = {'step': s, 'test': table[s]['A_test'][m]}
            s = argmin_step(table, S, 'A_test', m)
            testmin[m] = {'step': s, 'test': table[s]['A_test'][m]}
            e = min(extra, key=lambda r: r[1][m])
            many[m] = {'step': e[0], 'test': e[2][m]}
        many_testmin = {m: min(r[2][m] for r in extra) for m in NAMES}
        ranks = np.zeros(len(S))
        for m in NAMES:
            ranks += np.argsort(np.argsort([table[t]['A_dev'][m] for t in S]))
        chosen = S[int(np.argmin(ranks))]
        result['runs'][run] = {
            'checkpoints': len(S), 'candidates_many': len(extra),
            'released_per_metric_min_on_overlapping_validation': release,
            'released_appended_test_minimum': testmin,
            'many_candidates_per_metric_min_on_overlapping_validation': many,
            'many_candidates_test_minimum': many_testmin,
            'single_checkpoint_ranksum_on_disjoint_validation': {'step': chosen, 'test_independent_set': table[chosen]['B_test']},
            'final_checkpoint': {'step': S[-1], 'test_independent_set': table[S[-1]]['B_test']},
            'final_structure': table[S[-1]]['structure'], 'selected_structure': table[chosen]['structure'],
            'per_step': {str(k): v for k, v in table.items()}}
    with open(OUT/'diagnostics.json', 'w') as h:
        json.dump(result, h, indent=1)
    print('DONE', OUT/'diagnostics.json')


if __name__ == '__main__':
    main()
