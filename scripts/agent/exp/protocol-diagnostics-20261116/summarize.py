"""Print a compact summary of diagnostics.json (MMD x1000: degree / clustering / orbit / spectral)."""
import json, sys
from pathlib import Path

d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name('diagnostics.json')))
M = ['mmd_degree', 'mmd_clustering', 'mmd_4orbits', 'mmd_spectral']


def flat(x):
    return ' / '.join(f'{x[m]:.2f}' for m in M)


def sel(x):
    return ' / '.join('{:.2f}@{}'.format(x[m]['test'], x[m]['step']) for m in M)


print('paper HiGen SBM                    1.90 / 49.80 / 35.20 / 4.60')
print('real-vs-real test floor, mean     ', flat(d['real_vs_real_test_floor_mean']))
print('real-vs-real test floor, 2.5 pct  ', flat(d['real_vs_real_test_floor_p2.5']))
for r, v in d['runs'].items():
    print('==', r, '| checkpoints', v['checkpoints'], '| resampled candidates', v['candidates_many'])
    print('  released per-metric min (overlapping val):', sel(v['released_per_metric_min_on_overlapping_validation']))
    print('  released appended test-minimum row       :', sel(v['released_appended_test_minimum']))
    print('  many-candidate per-metric min (overlap)  :', sel(v['many_candidates_per_metric_min_on_overlapping_validation']))
    print('  many-candidate test minimum              :', flat(v['many_candidates_test_minimum']))
    s = v['single_checkpoint_ranksum_on_disjoint_validation']
    print('  single rank-sum (disjoint val) @', s['step'], ':', flat(s['test_independent_set']))
    s = v['final_checkpoint']
    print('  final @', s['step'], ':', flat(s['test_independent_set']))
K = ['communities', 'coarse_self', 'coarse_cross', 'coarse_cross_fraction', 'linked_pair_fraction',
     'cross_per_linked_pair', 'leaf_nodes', 'leaf_within', 'leaf_cross', 'leaf_cross_minus_coarse_cross',
     'leaf_within_minus_coarse_self', 'between_density']
rows = {'train': d['train_structure'], 'test': d['test_structure']}
for r, v in d['runs'].items():
    rows[r + ' final'] = v['final_structure']
for k in K:
    print(k.ljust(32), '  '.join('{}={:.4g}'.format(n.split('-')[0], s[k]) for n, s in rows.items()))
