"""Tables and figures for the model-behaviour analysis of the SBM backbone ablation (local split, job 75398).

Usage (repository root, after generate_local.py and extract_features.py):
  python scripts/agent/exp/backbone-ablation/analysis/summarize.py --analysis exp/ablation_backbone/analysis-20261122 \
      --report artifacts/reports/ablation-backbone/analysis
Writes summary.json and fig-*.png into --report.
"""
import argparse
from collections import defaultdict
import json
import lzma
from pathlib import Path
import pickle
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[4]))
from graph_analysis import DESCRIPTOR_KEYS, counter_tv, descriptor_matrix, prdc, uniqueness, simple  # noqa: E402
from utils.sbm_monitor import MMDReference, graph_features  # noqa: E402

ARMS = [('graphgps', 'GraphGPS', '#2a78d6'), ('grit', 'GRIT', '#eb6834'), ('gatedgcnplus', 'GatedGCN+', '#1baf7a')]
COLOR = {a: c for a, _, c in ARMS}
LABEL = {a: l for a, l, _ in ARMS}
SELECTED = {'graphgps': 60800, 'grit': 64000, 'gatedgcnplus': 25600}
REAL = {'train': '#b9b8b3', 'validation': '#8a8984', 'test': '#3d3c39'}
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e4e3df'
METRICS = ['mmd_degree', 'mmd_clustering', 'mmd_4orbits', 'mmd_spectral']


def style(ax, title, xlabel=None):
    ax.set_title(title, fontsize=10, color=INK, loc='left')
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9, color=MUTED)


def ckpt_label(arm, step):
    return {3200: 'early (3.2k)', 96000: 'final (96k)'}.get(step, f'selected ({step / 1000:g}k)') \
        if step != SELECTED[arm] else f'selected ({step / 1000:g}k)'


def mean(rows, key):
    return float(np.mean([r[key] for r in rows])) if rows else float('nan')


def rate(rows, fn):
    return float(np.mean([bool(fn(r)) for r in rows])) if rows else float('nan')


def group_stats(rows, ref):
    test, train = ref['test'], ref['train']
    held = ref['validation'] + ref['test']
    val_nn = np.array([r['nn_train'] for r in ref['validation'] + ref['test']])
    threshold = float(np.quantile(val_nn, 0.95))
    out = {'graphs': len(rows),
           'sbm_valid_louvain': rate(rows, lambda r: r['louvain_valid']),
           'sbm_valid_model_partition': rate(rows, lambda r: r['model_valid']),
           'blocks_louvain_mean': mean(rows, 'louvain_blocks'), 'blocks_model_mean': mean(rows, 'model_blocks'),
           'blocks_tv_vs_test': counter_tv([r['louvain_blocks'] for r in rows], [r['louvain_blocks'] for r in test]),
           'blocks_tv_vs_train': counter_tv([r['louvain_blocks'] for r in rows], [r['louvain_blocks'] for r in train]),
           'p_in_louvain': mean(rows, 'louvain_p_in'), 'p_out_louvain': mean(rows, 'louvain_p_out'),
           'p_in_model': mean(rows, 'model_p_in'), 'p_out_model': mean(rows, 'model_p_out'),
           'block_size_out_of_range_rate': rate(rows, lambda r: min(r['louvain_block_sizes']) < 20 or max(r['louvain_block_sizes']) > 40),
           'disconnected_rate': rate(rows, lambda r: r['components'] > 1),
           'isolated_node_rate': rate(rows, lambda r: r['isolated_nodes'] > 0),
           'degree_mean': mean(rows, 'degree_mean'), 'degree_std': mean(rows, 'degree_std'),
           'clustering': mean(rows, 'clustering'), 'spectral_gap': mean(rows, 'spectral_gap'),
           'degree_dispersion_model': float(np.nanmean([r['degree_dispersion_model'] for r in rows])),
           'degree_dispersion_louvain': float(np.nanmean([r['degree_dispersion_louvain'] for r in rows])),
           'novel_rate': rate(rows, lambda r: r['iso_train'] is None),
           'heldout_copy_rate': rate(rows, lambda r: r['iso_heldout'] is not None),
           'nn_train_mean': mean(rows, 'nn_train'), 'nn_test_mean': mean(rows, 'nn_test'),
           'nn_train_minus_test': float(np.mean([r['nn_train'] - r['nn_test'] for r in rows])),
           'near_copy_rate': rate(rows, lambda r: r['nn_train'] > threshold),
           'near_copy_threshold': threshold}
    if rows and 'root' in rows[0]:
        # root = (levels, target nodes, target undirected edges, directed edge count = 2 x edges)
        out['edge_error_mean'] = float(np.mean([r['edges'] - r['root'][2] for r in rows]))
        out['edge_abs_error_mean'] = float(np.mean([abs(r['edges'] - r['root'][2]) for r in rows]))
        out['edge_rel_abs_error_mean'] = float(np.mean([abs(r['edges'] - r['root'][2]) / r['root'][2] for r in rows]))
        out['node_error_mean'] = float(np.mean([r['nodes'] - r['root'][1] for r in rows]))
        out['node_abs_error_mean'] = float(np.mean([abs(r['nodes'] - r['root'][1]) for r in rows]))
        out['node_rel_abs_error_mean'] = float(np.mean([abs(r['nodes'] - r['root'][1]) / r['root'][1] for r in rows]))
        out['node_exact_rate'] = rate(rows, lambda r: r['nodes'] == r['root'][1])
    real_train, real_held = descriptor_matrix(train), descriptor_matrix(held)
    fake = descriptor_matrix(rows)
    out['prdc_vs_train'] = prdc(real_train, fake)
    out['prdc_vs_heldout'] = prdc(real_held, fake)
    return out


def wl_pairwise(vectors):
    v = np.stack(vectors)
    sims = v @ v.T
    iu = np.triu_indices(len(v), 1)
    return float(sims[iu].mean())


def conditional_diversity(rows, ref):
    by_root = defaultdict(list)
    for r in rows:
        by_root[r['root_index']].append(r)
    within, unique = [], []
    for items in by_root.values():
        within.append(wl_pairwise([r['wl'] for r in items]))
        unique.append(uniqueness([simple(r['leaf_graph']) for r in items]) if 'leaf_graph' in items[0] else np.nan)
    # Baseline: real training graphs of similar size are distinct draws from the generator.
    train = ref['train']
    baseline = []
    for items in by_root.values():
        n = items[0]['root'][1]
        peers = [r['wl'] for r in train if abs(r['nodes'] - n) <= 0.1 * n]
        if len(peers) >= 2:
            baseline.append(wl_pairwise(peers))
    return {'within_root_wl_similarity': float(np.mean(within)), 'real_same_size_wl_similarity': float(np.mean(baseline)),
            'roots': len(by_root), 'repeats_per_root': len(rows) // max(len(by_root), 1)}


def mmd_by_seed(rows, references, per_seed=None):
    """Biased TV-MMD per sampling seed. The estimator includes self-pairs, so its value depends on the number
    of generated graphs; compare groups only at the same per_seed count."""
    out = {name: {m: [] for m in METRICS} for name in references}
    for seed in sorted({r['seed'] for r in rows}):
        chosen = sorted((r for r in rows if r['seed'] == seed), key=lambda r: r['index'])[:per_seed]
        feats = graph_features([r['leaf_graph'] for r in chosen])
        for name, reference in references.items():
            scores, _ = reference.compare(feats)
            for m in METRICS:
                out[name][m].append(1000 * scores[m])
    return {name: {m: [float(np.mean(v)), float(np.std(v, ddof=1))] for m, v in d.items()} for name, d in out.items()}


def load_rows(path, with_wl=False):
    rows = pickle.load(open(path, 'rb'))
    if not with_wl:
        for r in rows:
            r.pop('wl', None)
    return rows


def attach_leaves(analysis, rows):
    """Re-attach generated leaf graphs (for MMD / uniqueness); features.pkl keeps only descriptors."""
    cache = {}
    for r in rows:
        key = (r['arm'], r['step'], r['kind'], r['sampler'])
        if key not in cache:
            path = analysis / 'local' / r['arm'] / f"step_{r['step']:09d}" / f"{r['kind']}-{r['sampler']}.pickle.xz"
            with lzma.open(path) as handle:
                cache[key] = {(s['seed'], s['index']): s['leaf'] for s in pickle.load(handle)}
        r['leaf_graph'] = cache[key][(r['seed'], r['index'])]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--analysis', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    args.report.mkdir(parents=True, exist_ok=True)
    F = args.analysis / 'features'
    ref_rows = load_rows(F / 'reference.pkl', with_wl=True)
    ref = {s: [r for r in ref_rows if r['split'] == s] for s in ('train', 'validation', 'test')}
    for split, tag in (('train', 'train'), ('validation', 'dev'), ('test', 'test')):
        for r in ref[split]:
            path = Path(f'data/paper_candidates/SBM/model_higen_{tag}_BFSDC_precompute/{tag}_{r["index"]}.p')
            r['leaf_graph'] = pickle.load(open(path, 'rb'))[0].to_networkx(level='all')[-1]
    server = load_rows(F / 'server.pkl', with_wl=True)
    local = load_rows(F / 'local.pkl', with_wl=True)
    attach_leaves(args.analysis, local)
    summary = {'reference': {}, 'checkpoints': {}, 'conditional': {}, 'dynamics': {}, 'likelihood': {}}

    # ---- reference baselines (the same measurements applied to real graphs)
    for split, rows in ref.items():
        stats = {k: v for k, v in group_stats(rows, ref).items() if not k.startswith(('prdc', 'novel', 'nn_', 'near'))}
        summary['reference'][split] = stats
    summary['reference']['test_vs_train_prdc'] = prdc(descriptor_matrix(ref['train']), descriptor_matrix(ref['test']))
    summary['reference']['validation_nn_train_mean'] = mean(ref['validation'], 'nn_train')
    summary['reference']['test_nn_train_mean'] = mean(ref['test'], 'nn_train')
    summary['reference']['heldout_nn_train_minus_test'] = float(np.mean([r['nn_train'] - r['nn_test'] for r in ref['validation']]))

    # ---- checkpoints: local samples, both samplers
    references = {'test': MMDReference([r['leaf_graph'] for r in ref['test']]),
                  'train': MMDReference([r['leaf_graph'] for r in ref['train']])}
    samples = [r for r in local if r['kind'] == 'samples']
    fixed = [r for r in local if r['kind'] == 'fixed']
    groups = defaultdict(list)
    for r in samples:
        groups[(r['arm'], r['step'], r['sampler'])].append(r)
    # Early and final checkpoints: use the 120 graphs generated on Piz at that step (same sampler, seeds 1234/2345/3456).
    for arm in SELECTED:
        for step in (3200, 96000):
            if (arm, step, 'released') in groups:
                continue
            rows = [dict(r) for r in server if r['arm'] == arm and r['step'] == step]
            path = args.analysis / 'piz' / arm / 'evaluations' / f'step_{step:09d}' / 'generated_graphs.pickle.xz'
            with lzma.open(path) as handle:
                hierarchies = pickle.load(handle)
            for r in rows:
                r['leaf_graph'] = hierarchies[r['index']][1]
                r['origin'] = 'server'
            groups[(arm, step, 'released')] = rows
    for (arm, step, sampler), rows in sorted(groups.items()):
        key = f'{arm}/{step}/{sampler}'
        stats = group_stats(rows, ref)
        stats['uniqueness'] = uniqueness([simple(r['leaf_graph']) for r in rows])
        stats['pairwise_wl_similarity'] = wl_pairwise([r['wl'] for r in rows])
        stats['origin'] = rows[0].get('origin', 'local')
        stats['mmd_x1000'] = mmd_by_seed(rows, references)
        stats['mmd_x1000_32_per_seed'] = mmd_by_seed(rows, references, per_seed=32)
        stats['generated_per_seed'] = len(rows) // len({r['seed'] for r in rows})
        summary['checkpoints'][key] = stats
        print('CKPT', key, {k: round(stats[k], 3) for k in ('sbm_valid_louvain', 'p_in_louvain', 'novel_rate', 'uniqueness')}, flush=True)
    summary['reference']['train_pairwise_wl_similarity'] = wl_pairwise([r['wl'] for r in ref['train']])
    summary['reference']['test_pairwise_wl_similarity'] = wl_pairwise([r['wl'] for r in ref['test']])
    fgroups = defaultdict(list)
    for r in fixed:
        fgroups[(r['arm'], r['step'], r['sampler'])].append(r)
    for (arm, step, sampler), rows in sorted(fgroups.items()):
        stats = conditional_diversity(rows, ref)
        by_root = defaultdict(list)
        for r in rows:
            by_root[r['root_index']].append(simple(r['leaf_graph']))
        stats['within_root_uniqueness'] = float(np.mean([uniqueness(v) for v in by_root.values()]))
        stats['within_root_sbm_valid'] = rate(rows, lambda r: r['louvain_valid'])
        summary['conditional'][f'{arm}/{step}/{sampler}'] = stats

    # ---- dynamics from server generations + server scalars
    dgroups = defaultdict(list)
    for r in server:
        dgroups[(r['arm'], r['step'])].append(r)
    for (arm, step), rows in sorted(dgroups.items()):
        metrics = json.loads((args.analysis / 'piz' / arm / 'evaluations' / f'step_{step:09d}' / 'metrics.json').read_text())
        s = metrics['scalars']
        summary['dynamics'][f'{arm}/{step}'] = {
            'sbm_valid_louvain': rate(rows, lambda r: r['louvain_valid']), 'p_in_louvain': mean(rows, 'louvain_p_in'),
            'p_out_louvain': mean(rows, 'louvain_p_out'), 'blocks_louvain_mean': mean(rows, 'louvain_blocks'),
            'novel_rate': rate(rows, lambda r: r['iso_train'] is None),
            'nn_train_minus_test': float(np.mean([r['nn_train'] - r['nn_test'] for r in rows])),
            'nn_train_mean': mean(rows, 'nn_train'),
            'validation_nll': s['validation/nll'], 'train_nll': s['train/eval_nll'],
            **{f'validation_{m}_x1000': s[f'validation/{m}_x1000'] for m in METRICS}}

    # ---- likelihood from local per-graph losses
    for path in sorted(args.analysis.glob('local/*/step_*/losses.json')):
        arm, step = path.parts[-3], int(path.parts[-2].split('_')[1])
        losses = json.loads(path.read_text())
        entry = {}
        for split, d in losses.items():
            nll = np.array([r['nll'] for r in d['records']])
            entry[split] = {'mean': float(nll.mean()), 'median': float(np.median(nll)), 'p90': float(np.quantile(nll, .9)),
                            'coarse': float(np.mean([r['level_0/community_nll'] for r in d['records']])),
                            'leaf_community': float(np.mean([r['leaf_community_nll'] for r in d['records']])),
                            'leaf_bipart': float(np.mean([r['leaf_bipart_nll'] for r in d['records']])),
                            'values': nll.tolist()}
        summary['likelihood'][f'{arm}/{step}'] = entry

    json.dump(summary, open(args.report / 'summary.json', 'w'), indent=1, default=float)
    figures(args, summary, ref, samples, fixed, server, local)
    print('WROTE', args.report, flush=True)


def ecdf(ax, values, **kw):
    v = np.sort(np.asarray(values, dtype=float))
    ax.step(v, np.arange(1, len(v) + 1) / len(v), where='post', **kw)


def figures(args, summary, ref, samples, fixed, server, local):
    sel = {a: [r for r in samples if r['arm'] == a and r['step'] == SELECTED[a] and r['sampler'] == 'released'] for a in SELECTED}

    # Figure 1: distribution fidelity at the selected checkpoints
    panels = [('louvain_p_in', 'Within-community density (Louvain)'), ('louvain_p_out', 'Between-community density (Louvain)'),
              ('louvain_blocks', 'Communities per graph (Louvain)'), ('block_sizes', 'Community size (Louvain)'),
              ('degree_dispersion_model', 'Within-community degree dispersion (var / binomial var)'), ('degree_std', 'Degree std'), ('clustering', 'Average clustering'),
              ('spectral_gap', 'Spectral gap (normalised Laplacian lambda_2)'), ('louvain_wald_p', 'SBM Wald test mean p-value')]
    fig, axes = plt.subplots(3, 3, figsize=(15, 11), constrained_layout=True)
    for ax, (key, title) in zip(axes.flat, panels):
        get = (lambda rows: [s for r in rows for s in r['louvain_block_sizes']]) if key == 'block_sizes' else \
              (lambda rows, k=key: [r[k] for r in rows])
        for split in ('train', 'test'):
            ecdf(ax, get(ref[split]), color=REAL[split], linewidth=3 if split == 'train' else 2,
                 linestyle='-' if split == 'test' else (0, (4, 2)), label=f'real {split}')
        for arm, label, color in ARMS:
            ecdf(ax, get(sel[arm]), color=color, linewidth=1.8, label=f'{label} @ {SELECTED[arm] / 1000:g}k')
        if key == 'louvain_p_in':
            ax.axvline(0.3, color=MUTED, linewidth=1, linestyle=':')
        if key == 'degree_dispersion_model':
            ax.axvline(1.0, color=MUTED, linewidth=1, linestyle=':')
        if key == 'louvain_wald_p':
            ax.axvline(0.9, color=MUTED, linewidth=1, linestyle=':')
        if key == 'block_sizes':
            for x in (20, 40):
                ax.axvline(x, color=MUTED, linewidth=1, linestyle=':')
        style(ax, title)
        ax.set_ylabel('ECDF', fontsize=8, color=MUTED)
    axes[0, 0].legend(frameon=False, fontsize=8, loc='lower right')
    fig.suptitle('Distribution fidelity at the selected checkpoints (192 local samples per arm vs real graphs; dotted = SBM generator values)',
                 fontsize=11, color=INK)
    fig.savefig(args.report / 'fig-1-distribution.png', dpi=120, facecolor='white')
    plt.close(fig)

    # Figure 2: training dynamics of generation behaviour (server evaluations)
    keys = [('validation_nll', 'Validation NLL (disjoint, 32 graphs)'), ('sbm_valid_louvain', 'SBM-valid fraction (Wald p > 0.9)'),
            ('p_in_louvain', 'Within-community density'), ('blocks_louvain_mean', 'Communities per graph'),
            ('nn_train_minus_test', 'Memorisation index: WL-sim to train minus to test'), ('validation_mmd_4orbits_x1000', 'Validation 4-orbit MMD x1000')]
    real_lines = {'sbm_valid_louvain': summary['reference']['test']['sbm_valid_louvain'],
                  'p_in_louvain': summary['reference']['test']['p_in_louvain'],
                  'blocks_louvain_mean': summary['reference']['test']['blocks_louvain_mean'],
                  'nn_train_minus_test': summary['reference']['heldout_nn_train_minus_test']}
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), constrained_layout=True)
    for ax, (key, title) in zip(axes.flat, keys):
        for arm, label, color in ARMS:
            pts = sorted((int(k.split('/')[1]), v[key]) for k, v in summary['dynamics'].items() if k.startswith(arm + '/'))
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, linewidth=1.8, label=label)
        if key in real_lines:
            ax.axhline(real_lines[key], color=REAL['test'], linewidth=1.5, linestyle=(0, (4, 2)),
                       label='real held-out' if key == 'nn_train_minus_test' else 'real test')
        style(ax, title, 'optimizer step')
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v / 1000:g}k'))
    axes[0, 1].legend(frameon=False, fontsize=8)
    fig.suptitle('Generation behaviour during training (120 graphs per evaluation, saved on Piz)', fontsize=11, color=INK)
    fig.savefig(args.report / 'fig-2-dynamics.png', dpi=120, facecolor='white')
    plt.close(fig)

    # Figure 3: likelihood generalisation
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), constrained_layout=True)
    for ax, (arm, label, color) in zip(axes[:3], ARMS):
        steps = [3200, SELECTED[arm], 96000]
        positions, data, colors = [], [], []
        for i, step in enumerate(steps):
            entry = summary['likelihood'].get(f'{arm}/{step}')
            for j, split in enumerate(('train', 'validation', 'test')):
                positions.append(i * 4 + j)
                data.append(entry[split]['values'])
                colors.append(REAL[split])
        parts = ax.boxplot(data, positions=positions, widths=0.75, patch_artist=True, showfliers=False,
                           medianprops={'color': INK})
        for patch, c in zip(parts['boxes'], colors):
            patch.set_facecolor(c)
            patch.set_edgecolor(MUTED)
        ax.set_xticks([1, 5, 9], [f'{s / 1000:g}k' for s in steps])
        ax.set_yscale('log')
        style(ax, f'{label}: per-graph NLL', 'checkpoint')
    handles = [matplotlib.patches.Patch(facecolor=REAL[s], edgecolor=MUTED, label=s) for s in ('train', 'validation', 'test')]
    axes[0].legend(handles=handles, frameon=False, fontsize=8, loc='upper left')
    ax = axes[3]
    for arm, label, color in ARMS:
        entry = summary['likelihood'][f'{arm}/{SELECTED[arm]}']
        nodes = [r['nodes'] for r in ref['test']]
        ax.scatter(nodes, entry['test']['values'], s=22, color=color, edgecolors='white', linewidths=0.6, label=label)
    style(ax, 'Test NLL vs graph size (selected checkpoints)', 'nodes')
    ax.legend(frameon=False, fontsize=8)
    fig.suptitle('Likelihood: memorisation of training graphs (box = IQR, whiskers 1.5 IQR, log scale)', fontsize=11, color=INK)
    fig.savefig(args.report / 'fig-3-likelihood.png', dpi=120, facecolor='white')
    plt.close(fig)

    # Figure 4: diversity, coverage and collapse
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)
    ax = axes[0]
    width = 0.25
    names = ['precision', 'recall', 'density', 'coverage']
    for i, (arm, label, color) in enumerate(ARMS):
        vals = [summary['checkpoints'][f'{arm}/{SELECTED[arm]}/released']['prdc_vs_heldout'][n] for n in names]
        ax.bar(np.arange(4) + (i - 1) * width, vals, width * 0.92, color=color, label=label)
    real = summary['reference']['test_vs_train_prdc']
    ax.scatter(np.arange(4), [real[n] for n in names], marker='_', s=500, color=INK, zorder=5, label='real test vs real train')
    ax.set_xticks(np.arange(4), names)
    style(ax, 'Precision / recall / density / coverage vs held-out real')
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    for i, (arm, label, color) in enumerate(ARMS):
        vals = [summary['conditional'][f'{arm}/{s}/released']['within_root_wl_similarity'] for s in (3200, SELECTED[arm], 96000)]
        ax.bar(np.arange(3) + (i - 1) * width, vals, width * 0.92, color=color, label=label)
    base = np.mean([v['real_same_size_wl_similarity'] for v in summary['conditional'].values()])
    ax.axhline(base, color=REAL['test'], linestyle=(0, (4, 2)), linewidth=1.5, label='distinct real graphs, same size')
    ax.set_xticks(np.arange(3), ['early (3.2k)', 'selected', 'final (96k)'])
    ax.set_ylim(0, 1)
    style(ax, 'Conditional collapse: WL similarity of 8 samples\nfrom the same root (size / edge budget)')
    ax.legend(frameon=False, fontsize=8, loc='lower right')
    ax = axes[2]
    real_all = descriptor_matrix(ref['train'] + ref['test'])
    mu, sd = real_all.mean(0), real_all.std(0) + 1e-9
    z = (real_all - mu) / sd
    _, _, vt = np.linalg.svd(z, full_matrices=False)
    proj = lambda rows: ((descriptor_matrix(rows) - mu) / sd) @ vt[:2].T
    for split in ('train', 'test'):
        p = proj(ref[split])
        ax.scatter(p[:, 0], p[:, 1], s=16, color=REAL[split], label=f'real {split}', zorder=2)
    for arm, label, color in ARMS:
        p = proj(sel[arm])
        ax.scatter(p[:, 0], p[:, 1], s=10, color=color, alpha=0.6, label=label, zorder=3, edgecolors='none')
    style(ax, 'Descriptor PCA (axes fitted on real graphs)', 'PC1')
    ax.legend(frameon=False, fontsize=8)
    fig.suptitle('Diversity and mode collapse at the selected checkpoints', fontsize=11, color=INK)
    fig.savefig(args.report / 'fig-4-diversity.png', dpi=120, facecolor='white')
    plt.close(fig)

    # Figure 5: sampler comparison (released argmax-mixture vs ancestral)
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2), constrained_layout=True)
    cols = [('sbm_valid_louvain', 'SBM-valid fraction'), ('p_in_louvain', 'Within-community density'),
            ('uniqueness', 'Unique (non-isomorphic) fraction')]
    for ax, (key, title) in zip(axes, cols):
        for i, (arm, label, color) in enumerate(ARMS):
            for j, sampler in enumerate(('released', 'ancestral')):
                v = summary['checkpoints'][f'{arm}/{SELECTED[arm]}/{sampler}'][key]
                ax.bar(i + (j - 0.5) * 0.38, v, 0.36, color=color, alpha=1 if sampler == 'released' else 0.45,
                       hatch=None if sampler == 'released' else '//', edgecolor='white')
        if key in ('sbm_valid_louvain', 'p_in_louvain'):
            ax.axhline(summary['reference']['test'][key], color=REAL['test'], linestyle=(0, (4, 2)), linewidth=1.5)
        ax.set_xticks(range(3), [LABEL[a] for a, _, _ in ARMS])
        style(ax, title)
    ax = axes[3]
    for i, (arm, label, color) in enumerate(ARMS):
        for j, sampler in enumerate(('released', 'ancestral')):
            m, s = summary['checkpoints'][f'{arm}/{SELECTED[arm]}/{sampler}']['mmd_x1000_32_per_seed']['test']['mmd_4orbits']
            ax.bar(i + (j - 0.5) * 0.38, m, 0.36, yerr=s, color=color, alpha=1 if sampler == 'released' else 0.45,
                   hatch=None if sampler == 'released' else '//', edgecolor='white', capsize=3)
    ax.set_xticks(range(3), [LABEL[a] for a, _, _ in ARMS])
    style(ax, 'Test 4-orbit MMD x1000 (32 graphs per seed, 3 seeds)')
    handles = [matplotlib.patches.Patch(facecolor=MUTED, label='released sampler (argmax mixture)'),
               matplotlib.patches.Patch(facecolor=MUTED, alpha=0.45, hatch='//', label='ancestral sampler (Algorithm 2)')]
    axes[0].legend(handles=handles, frameon=False, fontsize=8, loc='lower left')
    fig.suptitle('Sampler: released vs ancestral at the selected checkpoints (dashed = real test)', fontsize=11, color=INK)
    fig.savefig(args.report / 'fig-5-sampler.png', dpi=120, facecolor='white')
    plt.close(fig)

    # Figure 6: example adjacency matrices ordered by the model's communities
    fig, axes = plt.subplots(4, 4, figsize=(13, 13), constrained_layout=True)
    rng = np.random.default_rng(3)
    rows_by = [('real test', ref['test'], REAL['test'])] + [(f'{label} @ {SELECTED[a] / 1000:g}k', sel[a], color) for a, label, color in ARMS]
    for r_i, (name, rows, color) in enumerate(rows_by):
        picks = rng.choice(len(rows), 4, replace=False)
        for c_i, idx in enumerate(picks):
            row = rows[idx]
            leaf = row['leaf_graph']
            parts = {}
            for node, d in leaf.nodes(data=True):
                parts.setdefault(int(d.get('part_id_of_node', 0)), []).append(node)
            order = [n for p in sorted(parts) for n in parts[p]]
            adj = nx.to_numpy_array(simple(leaf), nodelist=order)
            ax = axes[r_i, c_i]
            ax.imshow(adj, cmap=matplotlib.colors.ListedColormap(['white', color]), interpolation='nearest')
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color(GRID)
            ax.set_title(f'{name}: n={leaf.number_of_nodes()}, K={len(parts)}, valid={row["louvain_valid"]}',
                         fontsize=8, color=INK, loc='left')
    fig.suptitle('Adjacency matrices ordered by community (model partition for generated, Louvain hierarchy for real)',
                 fontsize=11, color=INK)
    fig.savefig(args.report / 'fig-6-examples.png', dpi=110, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
