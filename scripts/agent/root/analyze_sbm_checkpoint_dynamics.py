"""Compare validation and test MMD using identical saved checkpoint samples."""

import argparse
import csv
import hashlib
import json
import lzma
import pickle
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr


METRICS = ('mmd_degree', 'mmd_clustering', 'mmd_4orbits', 'mmd_spectral')
LABELS = ('Degree', 'Clustering', 'Orbit', 'Spectral')
SEEDS = (1234, 2345, 3456)


def save_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def score(run_dir, output):
    from utils.evaluate_metrics import evaluate
    from utils.wandb_logging import track_run

    output.mkdir(parents=True, exist_ok=False)
    with (run_dir / 'training.yaml').open() as file:
        import yaml
        config = yaml.safe_load(file)
    reference_dir = Path(config['dataset']['data_path']) / 'DEV_TEST/SBM'
    references = {}
    hashes = {}
    for split, filename in [('validation', 'DEV_graphs_SBM.pickle'), ('test', 'TEST_graphs_SBM.pickle')]:
        path = reference_dir / filename
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open('rb') as file:
            references[split] = pickle.load(file)
    if [len(references[split]) for split in ('validation', 'test')] != [32, 40]:
        raise ValueError('Expected 32 validation and 40 test reference graphs')
    metadata = {'generated_graphs_per_seed': 32, 'seeds': SEEDS,
                'reference_counts': {key: len(value) for key, value in references.items()},
                'protocol': 'Same saved samples scored against both splits; post-training diagnostic',
                'run_directory': str(run_dir)}
    save_json(output / 'protocol.json', metadata)
    rows = []
    with track_run('checkpoint_dynamics', output, metadata) as tracking:
        if tracking is not None:
            (output / 'wandb_url.txt').write_text(tracking.url + '\n')
        for epoch in range(250, 5001, 250):
            if not (Path(config['test']['test_model_dir']) / f'model_snapshot_{epoch:07d}.pth').is_file():
                raise FileNotFoundError(f'Missing checkpoint {epoch}')
            for seed in SEEDS:
                path = Path(config['test']['test_model_dir']) / f'-validation-{epoch:04d}-{seed}' / f'gen_graphs_epoch_{epoch:07d}.pickle.xz'
                hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
                with lzma.open(path, 'rb') as file:
                    graphs = [hierarchy[-1] for hierarchy in pickle.load(file)]
                if len(graphs) != 32 or any(graph is None or len(graph) == 0 for graph in graphs):
                    raise ValueError(f'Invalid saved ensemble in {path}')
                for split, reference in references.items():
                    scores = evaluate(reference, graphs, METRICS)
                    if set(scores) != set(METRICS) or not np.isfinite(list(scores.values())).all():
                        raise ValueError(f'Invalid score for {epoch}, {seed}, {split}')
                    rows.append({'epoch': epoch, 'seed': seed, 'split': split,
                                 **{key: float(scores[key]) for key in METRICS}})
            save_json(output / 'scores.json', rows)
            if tracking is not None:
                tracking.log({'epoch': epoch, **{
                    f'{split}/{metric}': float(np.mean([row[metric] for row in rows if row['epoch'] == epoch and row['split'] == split]))
                    for split in references for metric in METRICS}})
            print(f'Completed validation and test at epoch {epoch}', flush=True)
    save_json(output / 'input-sha256.json', hashes)


def plot(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rows = json.loads((output / 'scores.json').read_text())
    epochs = np.array(sorted({row['epoch'] for row in rows}))
    if len(rows) != 120 or len({(row['epoch'], row['seed'], row['split']) for row in rows}) != 120:
        raise ValueError('Expected 20 checkpoints, three seeds and two splits')
    values = {}
    means = []
    for split in ('validation', 'test'):
        for metric in METRICS:
            values[split, metric] = np.array([[next(row[metric] for row in rows if
                (row['epoch'], row['seed'], row['split']) == (epoch, seed, split)) for seed in SEEDS] for epoch in epochs])
        for index, epoch in enumerate(epochs):
            means.append({'epoch': int(epoch), 'split': split, **{
                f'{metric}_{stat}': float(function(values[split, metric][index]))
                for metric in METRICS for stat, function in [('mean', np.mean), ('sd', lambda x: np.std(x, ddof=1))]}})
    for name, records in [('scores.csv', rows), ('checkpoint_means.csv', means)]:
        with (output / name).open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)

    correlations = []
    for metric, label in zip(METRICS, LABELS):
        validation = values['validation', metric].mean(axis=1)
        test = values['test', metric].mean(axis=1)
        correlations.append({'metric': label, 'checkpoints': len(epochs),
                             'pearson_r': float(pearsonr(validation, test).statistic),
                             'spearman_rho': float(spearmanr(validation, test).statistic)})
    save_json(output / 'correlations.json', correlations)
    with (output / 'correlations.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(correlations[0]))
        writer.writeheader()
        writer.writerows(correlations)

    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for axis, metric, label in zip(axes.flat, METRICS, LABELS):
        for split, color in [('validation', '#2377b4'), ('test', '#df752b')]:
            samples = values[split, metric]
            average, sd = samples.mean(axis=1), samples.std(axis=1, ddof=1)
            axis.plot(epochs, average, marker='o', markersize=3.5, color=color, label=split.title())
            axis.fill_between(epochs, average-sd, average+sd, color=color, alpha=0.14, linewidth=0)
        axis.set(title=label, xlabel='Training epoch', ylabel='MMD² · lower is better')
        axis.grid(alpha=0.18)
        axis.legend(frameon=False)
    fig.suptitle('SBM HiGen · validation and test across all 20 checkpoints\nIdentical saved samples for both splits · mean ± SD across 3 sampling seeds', fontsize=15)
    fig.savefig(output / 'checkpoint_dynamics.png', dpi=180)
    fig.savefig(output / 'checkpoint_dynamics.pdf')
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for axis, metric, label, correlation in zip(axes.flat, METRICS, LABELS, correlations):
        validation = values['validation', metric].mean(axis=1)
        test = values['test', metric].mean(axis=1)
        points = axis.scatter(validation, test, c=epochs, cmap='viridis', s=48)
        axis.set(title=f'{label}   r = {correlation["pearson_r"]:.3f},  ρ = {correlation["spearman_rho"]:.3f}',
                 xlabel='Validation MMD²', ylabel='Test MMD²')
        axis.grid(alpha=0.18)
    fig.colorbar(points, ax=axes, label='Training epoch', shrink=0.85)
    fig.suptitle('Validation–test association across 20 checkpoints\nCorrelations use the mean of 3 sampling seeds at each checkpoint', fontsize=14)
    fig.savefig(output / 'validation_test_correlation.png', dpi=180)
    fig.savefig(output / 'validation_test_correlation.pdf')
    plt.close(fig)
    print(json.dumps(correlations, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=Path('exp/sbm-higen-fresh-20261106'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plot-only', action='store_true')
    arguments = parser.parse_args()
    if not arguments.plot_only:
        score(arguments.run_dir, arguments.output)
    plot(arguments.output)
