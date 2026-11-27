"""Use one conversion, validation selection and scoring path for both backends."""
import lzma
import math
from pathlib import Path
import pickle
import statistics

import networkx as nx
import numpy as np

from experiments.gran_comparison.archived import native_sample
from experiments.gran_comparison.backends import gran_generate, higen_generate, read_arm, seed_all
from experiments.gran_comparison.inputs import METRICS, ROOT, digest, write_json
from scripts.evaluation_audit import audit_generated, score_graphs


def simple_graph(graph):
    if graph is None:
        return None
    converted = nx.Graph()
    converted.add_nodes_from(graph.nodes())
    converted.add_edges_from((u, v) for u, v in graph.edges() if u != v)
    return converted


def collect_metrics(refs, graphs, row):
    # Legacy structural MMD histograms use the NumPy float alias.
    np.float = float
    scores, orbit = score_graphs(refs, graphs)
    row['orbit'] = orbit
    if orbit['failed'] or not all(math.isfinite(value) for value in scores.values()):
        raise ValueError('Invalid evaluation: ORCA failure or nonfinite MMD')
    return scores


def evaluate(model, training, arm, output, epochs, seeds, count, archive=None):
    output.mkdir(parents=True, exist_ok=False)
    ordered, arrays = read_arm(arm)
    refs = {split: [simple_graph(nx.from_numpy_array(matrix)) for matrix in arrays[split].values()]
            for split in ('dev', 'test')}
    sample = {'higen': higen_generate, 'gran': gran_generate}[model]
    checkpoint_dir = Path(archive['checkpoint_dir']) if archive else training / 'checkpoints'
    candidates = {epoch: checkpoint_dir / f'model_snapshot_{epoch:07}.pth' for epoch in epochs}
    settings = {
        'kernel': 'gaussian_tv', 'metrics': list(METRICS), 'sample_count': count,
        'conversion': 'simple undirected, unweighted, strip self-loops, keep remaining vertices',
        'manifest_sha256': digest(arm / 'enzyme/split_manifest.json'),
        'scoring_source_sha256': {name: digest(ROOT / name) for name in
            ('scripts/evaluation_audit.py', 'utils/eval_helper.py', 'utils/dist_helper.py', 'utils/orca/orca')},
    }
    audit = {'model': model, 'settings': settings, 'runs': [], 'status': 'running',
             'ordered_graphs_sha256': digest(arm / 'ordered_graphs.json'),
             'split_counts': {split: len(rows) for split, rows in ordered.items()},
             'checkpoint_sha256': {epoch: digest(path) for epoch, path in candidates.items()}}
    validation = {}
    try:
        for epoch, checkpoint in candidates.items():
            validation[epoch] = {}
            for seed in seeds:
                seed_all(seed)
                folder = output / f'epoch_{epoch}_seed_{seed}'
                folder.mkdir()
                row = {'phase': 'validation', 'epoch': epoch, 'seed': seed}
                audit['runs'].append(row)
                if archive:
                    path = native_sample(Path(archive['evaluation']), epoch, seed)
                    row['archived_sample_sha256'] = digest(path)
                    if row['archived_sample_sha256'] != archive['sample_sha256'][f'{epoch}:{seed}']:
                        raise ValueError(f'Archived sample changed: {path}')
                    with lzma.open(path, 'rb') as stream:
                        records = pickle.load(stream)
                    native = [record[-1] if record else None for record in records]
                else:
                    native = sample(arm, checkpoint, seed, count, folder)
                graphs = [simple_graph(graph) for graph in native]
                samples = folder / 'graphs.pickle.xz'
                with lzma.open(samples, 'xb') as stream:
                    pickle.dump(graphs, stream)
                row['samples_sha256'] = digest(samples)
                row['native'] = {
                    'self_loops_removed': sum(nx.number_of_selfloops(g) for g in native if g is not None),
                    'node_counts': [g.number_of_nodes() for g in native if g is not None],
                    'isolate_counts': [len(list(nx.isolates(g))) for g in native if g is not None],
                }
                _, counts = audit_generated([[graph] for graph in graphs], count)
                row['generation'] = counts
                if counts['valid_nonempty'] != count or counts['returned_records'] != count:
                    raise ValueError('Generation count, missing or empty output check failed')
                validation[epoch][seed] = collect_metrics(refs['dev'], graphs, row)
                print(f'{model} validation epoch {epoch}, seed {seed}: {validation[epoch][seed]}', flush=True)
        selected = min(epochs, key=lambda epoch: statistics.mean(
            validation[epoch][seed][m] for seed in seeds for m in METRICS))
        test = {}
        for seed in seeds:
            with lzma.open(output / f'epoch_{selected}_seed_{seed}' / 'graphs.pickle.xz', 'rb') as stream:
                graphs = pickle.load(stream)
            row = {'phase': 'test', 'epoch': selected, 'seed': seed}
            audit['runs'].append(row)
            test[seed] = collect_metrics(refs['test'], graphs, row)
        if any(digest(path) != audit['checkpoint_sha256'][epoch] for epoch, path in candidates.items()):
            raise ValueError('Checkpoints changed during evaluation')
        write_json(output / 'results.json', {'epochs': list(epochs), 'seeds': list(seeds), 'selected_epoch': selected,
                   'selection': 'minimum mean validation MMD over metrics and generation seeds',
                   'validation': validation, 'test': test})
        audit['status'] = 'completed'
    except BaseException as exc:
        audit['status'] = 'failed'
        audit['error'] = repr(exc)
        raise
    finally:
        write_json(output / 'audit.json', audit)
