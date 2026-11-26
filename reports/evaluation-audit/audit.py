"""Isolated, evaluation-only audit. Never imports a model or invokes a decoder.

Run from any directory with the repository's .venv/bin/python -B.
All writes are confined to this directory (or --output beneath it).
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import importlib.metadata
import json
import lzma
import math
import os
from pathlib import Path
import pickle
import platform
import random
import sys
import time
import warnings

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('MPLCONFIGDIR', str(HERE / '.matplotlib'))
os.environ.setdefault('OMP_NUM_THREADS', '1')
import networkx as nx
import numpy as np
import igraph as ig
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance
from utils.graph_diversity import graph_signature
from utils.structural_metrics import binary_projection, histogram_mmd, validate_hierarchy

DATASETS = {
    'ws0': 'data/ws/ws120_n30_k4_p000/e60ed6fa4d05819b',
    'ws01': 'data/ws/ws120_n30_k4_p010/7ce784da8f42f988',
    'ws1': 'data/ws/ws120_n30_k4_p100/ee84fa57670cc469',
    'ba': 'data/ba/ba120_n30_m2/3124433ea041b3e0',
    'imdb': 'data/imdb/cache/imdb_binary120/156e72e4b6362d89',
}
BASELINE_SEEDS = [81001, 82002, 83003, 84004, 85005]
SCALARS = {'nodes': 'nodes', 'density': 'edge fraction', 'mean_degree': 'edges per node',
           'mean_clustering': 'coefficient', 'triangles': 'triangles per graph'}
METRICS = ['mmd2_degree', 'mmd2_clustering'] + [f'{k}_w1' for k in SCALARS]
GUARDS = {}
FEATURES = {}
CANONICAL = {}


def relative(path):
    return str(Path(path).resolve().relative_to(ROOT))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def guard(path):
    path = Path(path).resolve()
    GUARDS.setdefault(relative(path), sha(path))
    return path


def read_json(path):
    return json.loads(guard(path).read_text())


def load(path):
    path = guard(path)
    with (lzma.open(path, 'rb') if path.suffix == '.xz' else path.open('rb')) as f:
        return pickle.load(f)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()})


def discover():
    """Predefined inclusion: all main epoch30 runs and ALL saved extended epochs."""
    rows = []
    specifications = [
        ('reports/ws-multiseed-2026-11-13/protocol.json', 'ws'),
        ('reports/ba-multiseed-2026-11-13/protocol.json', 'ba'),
        ('reports/imdb-binary/protocol.json', 'imdb')]
    for protocol, family in specifications:
        for run in read_json(ROOT / protocol)['runs']:
            seed = run['training_seed']
            ds = {'p000': 'ws0', 'p010': 'ws01', 'p100': 'ws1'}[run['condition']] if family == 'ws' else family
            report = Path(protocol).parent / (f'{run["condition"]}-seed{seed}-evaluation.json' if family == 'ws' else f'seed{seed}-evaluation.json')
            rows.append(dict(dataset=ds, condition='imdb-a' if ds == 'imdb' else ds,
                             seed=seed, epoch=30, scope='historical', run_dir=run['run_dir'],
                             generated=run['run_dir'] + '/-generation60/gen_graphs_epoch_0000030.pickle.xz',
                             metrics=str(report), sampling=run['run_dir'] + '/-generation60/sampling_rng_audit.json',
                             checkpoint=run['run_dir'] + '/model_snapshot_0000030.pth'))
    for variant, parent, report in [
        ('b', 'exp/imdb_hierarchy_sensitivity/sc0_7001', 'reports/imdb-hierarchy-sensitivity'),
        ('c', 'exp/imdb_hierarchy_swap/C', 'reports/imdb-hierarchy-swap'),
        ('d', 'exp/imdb_hierarchy_swap/D', 'reports/imdb-hierarchy-swap')]:
        for seed in (51101, 52202, 53303):
            run = f'{parent}/imdb_binary120/-seed{seed}'
            name = f'{variant.upper()}-seed{seed}' if variant in 'cd' else f'seed{seed}'
            rows.append(dict(dataset='imdb', condition='imdb-' + variant, seed=seed, epoch=30,
                             scope='historical', run_dir=run,
                             generated=run + '/-generation60/gen_graphs_epoch_0000030.pickle.xz',
                             metrics=f'{report}/{name}-evaluation.json',
                             sampling=run + '/-generation60/sampling_rng_audit.json',
                             checkpoint=run + '/model_snapshot_0000030.pth'))
    for condition in ('ws0', 'imdb-a', 'imdb-b'):
        for graph_path in sorted((ROOT / 'reports/extended-training' / condition).glob('seed*/evaluation/epoch_*/generated.pickle.xz')):
            directory = graph_path.parents[2]
            epoch = int(graph_path.parent.name.split('_')[1])
            rows.append(dict(dataset='imdb' if condition.startswith('imdb') else 'ws0', condition=condition,
                             seed=int(directory.name[4:]), epoch=epoch, scope='extended',
                             run_dir=relative(directory), generated=relative(graph_path),
                             metrics=relative(graph_path.parent / 'metrics.json'),
                             sampling=relative(graph_path.parent / 'sampling.json'),
                             checkpoint=relative(directory / f'checkpoints/epoch_{epoch:04d}.pt')))
    for i, row in enumerate(rows):
        row['id'] = f'{row["scope"]}-{row["condition"]}-{row["seed"]}-e{row["epoch"]}'
    return rows


def topology_classes(graphs):
    """Exact binary isomorphism by BLISS canonical labeling, not hash heuristics."""
    classes = {}
    labels, sizes = [], []
    for g in graphs:
        signature = graph_signature(g)
        if signature not in CANONICAL:
            mapping = {node:i for i,node in enumerate(g)}
            graph = ig.Graph(n=len(g), edges=[(mapping[u],mapping[v]) for u,v in g.edges()], directed=False)
            canonical = graph.permute_vertices(graph.canonical_permutation())
            CANONICAL[signature] = (len(g), tuple(sorted(tuple(sorted(edge)) for edge in canonical.get_edgelist())))
        key = CANONICAL[signature]
        if key not in classes:
            found = len(sizes)
            sizes.append(0)
            classes[key] = found
        found = classes[key]
        sizes[found] += 1
        labels.append(found)
    n = len(graphs)
    return dict(classes=len(sizes), uniqueness_fraction=len(sizes) / n if n else None,
                class_sizes=sorted(sizes, reverse=True), labels=labels,
                largest_class_fraction=max(sizes, default=0) / n if n else None,
                inverse_simpson_topology_count=n * n / sum(x*x for x in sizes) if n else None,
                algorithm='Exact BLISS canonical labeling (python-igraph)',
                note='Inverse Simpson count describes structural concentration, NOT inferential effective sample size.')


def features(graph):
    key = graph_signature(graph)
    if key not in FEATURES:
        n = len(graph)
        if not n or graph.is_directed() or graph.is_multigraph() or nx.number_of_selfloops(graph):
            raise ValueError('Scalar/histogram metrics require nonempty simple undirected loop-free graphs; no filtering')
        degrees = list(dict(graph.degree()).values())
        cl = list(nx.clustering(graph, weight=None).values())
        FEATURES[key] = dict(nodes=n, edges=graph.number_of_edges(), density=float(nx.density(graph)),
                             mean_degree=float(np.mean(degrees)), mean_clustering=float(np.mean(cl)),
                             triangles=int(sum(nx.triangles(graph).values()) // 3),
                             connected=nx.is_connected(graph), components=nx.number_connected_components(graph),
                             degree_hist=np.bincount(degrees).astype(float) / n,
                             clustering_hist=np.histogram(cl, bins=100, range=(0, 1))[0].astype(float) / n)
    return FEATURES[key]


def hist_mmd(a, b, kind, unbiased=False):
    vectors = [x[kind + '_hist'] for x in a + b]
    width = max(map(len, vectors))
    z = np.stack([np.pad(v, (0, width - len(v))) for v in vectors])
    kernel = np.exp(-0.5 * (cdist(z, z, 'cityblock') / 2) ** 2)
    n, m = len(a), len(b)
    aa, bb, ab = kernel[:n, :n], kernel[n:, n:], kernel[:n, n:]
    if unbiased:
        if min(n, m) < 2:
            return None
        return float((aa.sum()-np.trace(aa))/(n*(n-1)) + (bb.sum()-np.trace(bb))/(m*(m-1)) - 2*ab.mean())
    return float(aa.mean() + bb.mean() - 2*ab.mean())


def summarize(values):
    return dict(mean=float(np.mean(values)), sd=float(np.std(values)),
                minimum=float(min(values)), maximum=float(max(values)))


def evaluate(reference, generated, hierarchies=None):
    result = {'reference_count': len(reference), 'generated_count': len(generated)}
    validity, projected = [], []
    for i, original in enumerate(generated):
        issues = []
        hierarchy_error = None
        if hierarchies is not None:
            try:
                validate_hierarchy(hierarchies[i])
            except Exception as exc:
                hierarchy_error = f'{type(exc).__name__}: {exc}'
        try:
            if original.is_directed() or original.is_multigraph() or not len(original) or nx.number_of_selfloops(original):
                issues.append('not nonempty simple undirected loop-free')
            weights = [float(d.get('edge_weight', d.get('weight', 1))) for _, _, d in original.edges(data=True)]
            if any(not math.isfinite(w) or w <= 0 or not w.is_integer() for w in weights):
                issues.append('nonpositive, nonfinite or noninteger original weight')
            g = binary_projection(original)
            features(g)
            projected.append(g)
        except Exception as exc:
            issues.append(f'undefined topology metrics: {exc}')
        validity.append(dict(sample=i, basic_valid=not issues, issues=issues,
                             hierarchy_valid=hierarchy_error is None if hierarchies is not None else None,
                             hierarchy_error=hierarchy_error))
    result['validity'] = validity
    result['basic_valid_count'] = sum(v['basic_valid'] for v in validity)
    result['hierarchy_valid_count'] = sum(v['hierarchy_valid'] for v in validity) if hierarchies is not None else None
    if len(projected) != len(generated):
        result['metrics_unavailable'] = 'At least one sample has undefined topology metrics. No subset was substituted.'
        return result
    refs = [binary_projection(g) for g in reference]
    a, b = [features(g) for g in refs], [features(g) for g in projected]
    for kind in ('degree', 'clustering'):
        result['mmd2_' + kind] = hist_mmd(a, b, kind)
        result['unbiased_mmd2_' + kind] = hist_mmd(a, b, kind, unbiased=True)
    for key, unit in SCALARS.items():
        av, bv = [v[key] for v in a], [v[key] for v in b]
        result[key + '_w1'] = float(wasserstein_distance(av, bv))
        result[key + '_abs_mean_difference'] = abs(float(np.mean(av) - np.mean(bv)))
        result[key + '_reference'] = summarize(av)
        result[key + '_generated'] = summarize(bv)
    result['connectivity_fraction'] = float(np.mean([v['connected'] for v in b]))
    result['diversity'] = topology_classes(projected)
    result['labeled_binary_unique'] = len({graph_signature(g) for g in projected})
    result['labeled_weighted_unique'] = len({graph_signature(g, weighted=True) for g in generated})
    result['per_graph'] = [{k: v for k, v in row.items() if not k.endswith('_hist')} for row in b]
    return result


def inventory():
    rows = discover()
    required = set()
    for row in rows:
        required.update(row[k] for k in ('generated', 'metrics', 'sampling', 'checkpoint'))
        required.add(row['run_dir'] + ('/source-cache.json' if row['scope'] == 'extended' else '/data_provenance.json'))
    for folder in DATASETS.values():
        required.update([folder + '/manifest.json', folder + '/raw_graphs.pickle'])
    missing = sorted(p for p in required if not (ROOT / p).is_file())
    if missing:
        return dict(runs=rows, missing=missing, ready=False)
    return dict(runs=rows, missing=[], ready=True,
                counts=dict(Counter(row['scope'] for row in rows)),
                selection='All 24 historical final epoch30 runs (five families plus IMDB B/C/D); all existing numeric extended checkpoints, no quality-based selection.')


def source_cohorts():
    data, audit = {}, {}
    for name, folder in DATASETS.items():
        path = ROOT / folder
        manifest, raw = read_json(path / 'manifest.json'), load(path / 'raw_graphs.pickle')
        splits = manifest['splits']
        assert [len(splits[k]) for k in ('train', 'dev', 'test')] == [84, 12, 24]
        flat = sum([splits[k] for k in ('train', 'dev', 'test')], [])
        assert len(set(flat)) == len(raw) == 120 and sorted(flat) == list(range(120))
        ids = manifest.get('source_ids', list(range(120)))
        assert len(set(ids)) == len(ids)
        for i, g in enumerate(raw):
            assert len(g) == manifest['graphs'][i]['nodes'] and g.number_of_edges() == manifest['graphs'][i]['edges']
            assert not nx.number_of_selfloops(g)
        # Validate archived hierarchy references, without calling cache preparation.
        for i in range(120):
            hierarchy = load(path / f'hierarchy_{i:04d}_BFSDC.pickle')
            levels = hierarchy.to_networkx(level='all', add_child_cluster=True)
            validate_hierarchy(levels)
            assert nx.vf2pp_is_isomorphic(binary_projection(raw[i]), binary_projection(levels[-1]))
        topology = topology_classes([binary_projection(g) for g in raw])
        labels = topology['labels']
        train_labels = {labels[i] for i in splits['train']}
        audit[name] = dict(cache=folder, cache_id=manifest['cache_id'], source_ids=ids, splits=splits,
                           split_source_ids={k: [ids[i] for i in v] for k, v in splits.items()},
                           all_hierarchies_valid=True, source_to_cached_leaf_topology_preserved=True,
                           cohort_diversity=topology,
                           split_diversity={k: topology_classes([binary_projection(raw[i]) for i in v]) for k, v in splits.items()},
                           test_structures_seen_in_train=sum(labels[i] in train_labels for i in splits['test']),
                           all_source_properties=[{k:v for k,v in features(binary_projection(g)).items() if not k.endswith('_hist')} for g in raw])
        data[name] = dict(manifest=manifest, raw=raw, train=[raw[i] for i in splits['train']],
                          test=[raw[i] for i in splits['test']], ids=ids)
    return data, audit


def verify_run(row, cohort):
    p = ROOT / row['run_dir']
    metrics = read_json(ROOT / row['metrics'])
    sampling = read_json(ROOT / row['sampling'])
    assert metrics['reference_ids'] == cohort['manifest']['splits']['test']
    assert metrics['generated_count'] == 60
    checkpoint = guard(ROOT / row['checkpoint'])
    if 'checkpoint_sha256' in metrics:
        assert metrics['checkpoint_sha256'] == sha(checkpoint)
    if row['scope'] == 'historical':
        provenance = read_json(p / 'data_provenance.json')
        assert provenance['generation_statistics_fit_ids'] == provenance['train']
        name = cohort['manifest']['identity']['name']
        for split, indices in cohort['manifest']['splits'].items():
            expected = [f'{name}_source{cohort["ids"][i]:04d}' if row['dataset'] == 'imdb' else f'{name}_{i:04d}' for i in indices]
            assert provenance[split] == expected
        # Coarsening variants must preserve raw sources and all split indices.
        if row['dataset'] == 'imdb':
            cache = ROOT / 'data/imdb/cache/imdb_binary120' / provenance['cache_id']
            manifest = read_json(cache / 'manifest.json')
            assert manifest['source_ids'] == cohort['ids'] and manifest['splits'] == cohort['manifest']['splits']
            raw = load(cache / 'raw_graphs.pickle')
            assert [graph_signature(binary_projection(g)) for g in raw] == [graph_signature(binary_projection(g)) for g in cohort['raw']]
        batches = sampling['batches']
        assert sampling['seed_resets_in_graph_loop'] == 0 and len(batches) == 60
        assert len({x['torch_rng_before'] for x in batches}) == 60
        assert all(batches[i]['torch_rng_after'] == batches[i+1]['torch_rng_before'] for i in range(59))
        seed = sampling['sampling_seed']
    else:
        provenance = read_json(p / 'source-cache.json')
        assert provenance['source_ids'] == cohort['ids'] and provenance['splits'] == cohort['manifest']['splits']
        stats = read_json(p / 'training-statistics.json')
        assert stats['fit_source_ids'] == [cohort['ids'][i] for i in cohort['manifest']['splits']['train']]
        assert sampling['resets_inside_loop'] == 0
        rng = sampling['rng']
        assert len(rng) == 60 and len({x['torch_before'] for x in rng}) == 60
        assert all(rng[i]['torch_after'] == rng[i+1]['torch_before'] for i in range(59))
        seed = sampling['seed']
    levels = load(ROOT / row['generated'])
    assert len(levels) == 60
    return levels, metrics, dict(reference_ids_match=True, train_only_fit_ids_match=True,
                                 continuous_sampling_rng=True, sampling_seed=seed,
                                 checkpoint_sha256=sha(checkpoint),
                                 generated_sha256=sha(ROOT / row['generated']))


def degree_switch(graph, rng, attempts_per_edge=20):
    """Fixed-attempt symmetric double-edge switch chain; no connectivity constraint.

    Uniformly choose two distinct edges and orient both randomly; reject loops,
    repeated endpoints and existing proposed edges. Rejections leave state intact.
    Degree sequence, n and m are exact invariants. Finite chains are NOT asserted
    to be uniform/mixed. Complete graphs naturally accept zero switches.
    """
    g = nx.Graph(graph)
    edges = list(g.edges())
    before = dict(g.degree())
    accepted = 0
    attempts = attempts_per_edge * len(edges) if len(edges) >= 2 else 0
    for _ in range(attempts):
        i, j = rng.sample(range(len(edges)), 2)
        u, v = edges[i]; x, y = edges[j]
        if rng.randrange(2): u, v = v, u
        if rng.randrange(2): x, y = y, x
        if len({u, v, x, y}) != 4 or g.has_edge(u, x) or g.has_edge(v, y):
            continue
        g.remove_edges_from([(u, v), (x, y)])
        g.add_edges_from([(u, x), (v, y)])
        edges[i], edges[j] = (u, x), (v, y)
        accepted += 1
    assert dict(g.degree()) == before and g.number_of_edges() == graph.number_of_edges()
    assert not nx.number_of_selfloops(g)
    return g, dict(attempts=attempts, accepted=accepted,
                   changed_edge_fraction=len(set(graph.edges()) ^ set(g.edges())) / (2*max(1, len(edges))))


def baselines(cohort, seed, count=60):
    # Same training-source draws for both baseline families; private graph RNGs.
    rng = random.Random(seed)
    selections = [rng.randrange(84) for _ in range(count)]
    generated, diagnostics = {}, []
    er, degree = [], []
    for i, index in enumerate(selections):
        source = binary_projection(cohort['train'][index])
        graph_seed = seed * 1000 + i
        er.append(nx.gnp_random_graph(len(source), nx.density(source), seed=graph_seed))
        g, info = degree_switch(source, random.Random(graph_seed + 1000000000))
        degree.append(g)
        position = cohort['manifest']['splits']['train'][index]
        diagnostics.append(dict(sample=i, training_position=index, source_id=cohort['ids'][position],
                                n=len(source), density=nx.density(source), graph_seed=graph_seed, **info))
    generated['er_train_joint'] = er
    generated['degree_switch_train'] = degree
    return generated, diagnostics


def smoke():
    graphs = [nx.cycle_graph(12), nx.disjoint_union(nx.cycle_graph(6), nx.cycle_graph(6)), nx.complete_graph(5)]
    for kind in ('degree', 'clustering'):
        a, b = [features(g) for g in graphs[:2]], [features(graphs[-1])]
        assert abs(hist_mmd(a, b, kind) - histogram_mmd(graphs[:2], graphs[-1:], kind)) < 1e-12
        assert hist_mmd(a, a, kind) == 0
        assert histogram_mmd(graphs[:1], graphs[1:2], kind) == 0
    assert wasserstein_distance([1, 3], [2, 2]) == 1 and abs(np.mean([1, 3])-np.mean([2, 2])) == 0
    ring = nx.watts_strogatz_graph(30, 4, 0, seed=1)
    rewired, info = degree_switch(ring, random.Random(123))
    again, info2 = degree_switch(ring, random.Random(123))
    assert graph_signature(rewired) == graph_signature(again) and info == info2 and info['accepted'] > 0
    clique = nx.complete_graph(8)
    fixed, info = degree_switch(clique, random.Random(123))
    assert info['accepted'] == 0 and graph_signature(fixed) == graph_signature(clique)
    invalid = evaluate(graphs[:1], [nx.Graph()])
    assert invalid['generated_count'] == 1 and invalid['basic_valid_count'] == 0 and 'metrics_unavailable' in invalid
    hierarchy_failure = evaluate(graphs[:1], graphs[:1], hierarchies=[[graphs[0]]])
    assert hierarchy_failure['hierarchy_valid_count'] == 0 and hierarchy_failure['mmd2_degree'] == 0
    weighted = nx.Graph(); weighted.add_nodes_from(range(3)); weighted.add_edge(0, 1, edge_weight=2); weighted.add_edge(1, 2, edge_weight=0)
    before = graph_signature(weighted, True)
    assert len(binary_projection(weighted)) == 3 and binary_projection(weighted).number_of_edges() == 1
    assert graph_signature(weighted, True) == before
    for g in graphs + [ring, rewired, clique]:
        permutation = list(g); random.Random(42).shuffle(permutation)
        relabeled = nx.relabel_nodes(g, dict(zip(g, permutation)))
        assert topology_classes([g, relabeled])['classes'] == 1
    assert topology_classes(graphs[:2])['classes'] == 2
    return {'passed': True, 'checks': ['kernel agreement with original helper', 'zero self MMD',
            'nonisomorphic connected/disconnected graphs indistinguishable by both histograms',
            'unpaired W1 differs from absolute mean difference', 'exact degree and deterministic switching',
            'zero-switch clique retained', 'empty sample retained and metrics unavailable',
            'hierarchy failure retained in topology evaluation', 'binary projection preserves original and isolates',
            'BLISS relabeling invariance and nonisomorphic fixture separation']}


def flatten(row, metrics):
    out = {k: row[k] for k in ('id', 'dataset', 'condition', 'seed', 'epoch', 'scope') if k in row}
    out.update({k: metrics[k] for k in METRICS if k in metrics})
    for key in SCALARS:
        if key + '_generated' in metrics:
            out[key + '_generated_mean'] = metrics[key + '_generated']['mean']
            out[key + '_reference_mean'] = metrics[key + '_reference']['mean']
            out[key + '_abs_mean_difference'] = metrics[key + '_abs_mean_difference']
    for k in ('basic_valid_count', 'hierarchy_valid_count', 'connectivity_fraction', 'reference_count', 'generated_count'):
        out[k] = metrics.get(k)
    if 'diversity' in metrics:
        out['topology_classes'] = metrics['diversity']['classes']
        out['uniqueness_fraction'] = metrics['diversity']['uniqueness_fraction']
    return out


def aggregate(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    summary = []
    for label, group in groups.items():
        values = dict(zip(keys, label)); values['replicates'] = len(group)
        for key in group[0]:
            if key in keys or key in ('seed', 'epoch') or not all(isinstance(r.get(key), (float, int)) and not isinstance(r.get(key), bool) for r in group):
                continue
            vals = [r[key] for r in group]
            values[key + '_mean'] = float(np.mean(vals))
            values[key + '_sample_sd'] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
        summary.append(values)
    return summary


def run(output):
    started = time.perf_counter()
    inv = inventory()
    if not inv['ready']:
        raise FileNotFoundError(json.dumps(inv['missing']))
    if output.exists():
        raise FileExistsError('Choose a new --output; audit runs are not overwritten.')
    output.mkdir(parents=True)
    protocol = dict(selection=inv['selection'], baseline_seeds=BASELINE_SEEDS, generated_per_baseline=60,
                    real_real_resamples=20, real_real_seed=91000, degree_switch_attempts_per_edge=20,
                    kernel='exp(-TV(normalized per-graph histograms)^2/2)', sigma=1,
                    clustering_bins=100, clustering_range=[0, 1], estimator='biased V-statistic including diagonal',
                    diagnostic_estimator='unbiased U-statistic, can be negative; no replacement of historical metrics',
                    scalar_distance='1-Wasserstein; graph samples unpaired; absolute mean difference separately',
                    scalar_units=SCALARS, effective_sample_caution='inverse Simpson topology count is not inferential ESS',
                    baseline_fit='84 training graphs only, empirical joint (n,density) for ER; training-source degree sequences for switching',
                    provenance='All prior test findings and new held-out comparisons are exploratory; no checkpoint/parameter selection.',
                    environment={'python':platform.python_version(), **{p:importlib.metadata.version(p) for p in ['numpy','scipy','networkx','torch','matplotlib','igraph']}})
    write_json(output / 'protocol.json', protocol)
    write_json(output / 'inventory.json', inv)
    data, sources = source_cohorts()
    write_json(output / 'sources.json', sources)
    rows, full = [], []
    for i, item in enumerate(inv['runs']):
        cohort = data[item['dataset']]
        levels, old, verification = verify_run(item, cohort)
        metrics = evaluate(cohort['test'], [g[-1] for g in levels], levels)
        for key in ('mmd2_degree', 'mmd2_clustering'):
            assert abs(metrics[key] - old[key]) < 1e-12, (item['id'], key, metrics[key], old[key])
        result = {**item, 'metrics': metrics, 'original_metrics_file': item['metrics'],
                  'verification': verification, 'historical_mmd_reproduced': True}
        # item already has metrics path; replace it intentionally with results.
        full.append(result)
        rows.append(flatten(item, metrics))
        with (output / 'runs.jsonl').open('a') as f:
            f.write(json.dumps(result, allow_nan=False) + '\n')
        print(f'HiGen {i+1}/{len(inv["runs"])} {item["id"]}', flush=True)
    baseline_rows, real_rows = [], []
    for ds_index, (name, cohort) in enumerate(data.items()):
        for seed in BASELINE_SEEDS:
            sets, diagnostics = baselines(cohort, seed)
            for method, graphs in sets.items():
                dest = output / 'baselines' / name / f'{method}-{seed}.pickle.xz'
                dest.parent.mkdir(parents=True, exist_ok=True)
                with lzma.open(dest, 'wb') as f:
                    pickle.dump(graphs, f)
                metrics = evaluate(cohort['test'], graphs)
                item = dict(id=f'{name}-{method}-{seed}', dataset=name, condition=method, seed=seed, epoch=0, scope='baseline')
                baseline_rows.append(flatten(item, metrics))
                write_json(dest.with_suffix('.json'), dict(**item, metrics=metrics, training_source_draws=diagnostics,
                                                          artifact_sha256=sha(dest)))
            print(f'Baseline {name} seed {seed}', flush=True)
        for rep in range(20):
            seed = 91000 + ds_index * 100 + rep
            permutation = np.random.RandomState(seed).permutation(84)
            # All 84 training IDs are divided into disjoint 24/60 samples.
            a = [cohort['train'][i] for i in permutation[:24]]
            b = [cohort['train'][i] for i in permutation[24:]]
            for method, reference in [('real_real_disjoint_train', a), ('real_train_vs_fixed_test', cohort['test'])]:
                metrics = evaluate(reference, b)
                item = dict(id=f'{name}-{method}-{rep}', dataset=name, condition=method, seed=seed, epoch=0, scope='calibration')
                real_rows.append(flatten(item, metrics))
                write_json(output / 'calibration' / f'{item["id"]}.json', dict(**item, metrics=metrics,
                           generated_training_positions=[int(i) for i in permutation[24:]],
                           reference_training_positions=[int(i) for i in permutation[:24]] if method == 'real_real_disjoint_train' else None))
        print(f'Calibration {name} complete', flush=True)
    write_csv(output / 'higen-per-run.csv', rows)
    write_csv(output / 'baseline-per-seed.csv', baseline_rows)
    write_csv(output / 'real-real-per-resample.csv', real_rows)
    summaries = aggregate(rows, ['scope','dataset','condition','epoch']) + aggregate(baseline_rows + real_rows, ['scope','dataset','condition'])
    write_csv(output / 'summary.csv', summaries)
    write_json(output / 'summary.json', summaries)
    for p in [ROOT/'utils/structural_metrics.py', ROOT/'utils/dist_helper.py', ROOT/'utils/eval_helper.py', ROOT/'utils/graph_diversity.py', Path(__file__)]:
        guard(p)
    changed = [p for p, digest in GUARDS.items() if sha(ROOT / p) != digest]
    assert not changed, changed
    write_json(output / 'integrity.json', dict(guarded_files=GUARDS, all_inputs_unchanged=True,
                                             runs=len(rows), all_archived_mmd_reproduced=True,
                                             seconds=time.perf_counter()-started))
    print(json.dumps({'runs':len(rows), 'baseline_replicates':len(baseline_rows), 'calibration_comparisons':len(real_rows), 'seconds':time.perf_counter()-started}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['inventory','smoke','run'], required=True)
    parser.add_argument('--output', default=str(HERE / 'results'))
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if not output.is_relative_to(HERE):
        parser.error('--output must remain within reports/evaluation-audit')
    if args.mode == 'inventory':
        result = inventory(); write_json(HERE / 'availability.json', result)
        print(json.dumps({k:v for k,v in result.items() if k != 'runs'}, indent=2))
        if not result['ready']: sys.exit(2)
    elif args.mode == 'smoke':
        result = smoke(); write_json(HERE / 'smoke.json', result); print(json.dumps(result, indent=2))
    else:
        run(output)
