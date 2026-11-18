"""Resample Attempt 1 checkpoints on the previously inspected SBM split."""

import argparse
import json
import lzma
import pickle
from pathlib import Path

import numpy as np
import torch

from higen_runner import HiGeN_Runner
from utils.arg_helper import get_config
from utils.evaluate_metrics import evaluate
from utils.wandb_logging import track_run


STATS = ['mmd_degree', 'mmd_clustering', 'mmd_4orbits', 'mmd_spectral']


def leaf_statistics(graphs):
    rows = []
    for graph in graphs:
        sizes = np.unique([node['part_id_of_node'] for _, node in graph.nodes(data=True)], return_counts=True)[1]
        within_capacity = sum(int(size) * (int(size) - 1) // 2 for size in sizes)
        total_capacity = graph.number_of_nodes() * (graph.number_of_nodes() - 1) // 2
        edges = [(u, v, data['edge_weight']) for u, v, data in graph.edges(data=True) if u != v]
        within = sum(graph.nodes[u]['part_id_of_node'] == graph.nodes[v]['part_id_of_node'] for u, v, _ in edges)
        rows.append({
            'nodes': graph.number_of_nodes(),
            'edges': len(edges),
            'repeated_edges': sum(float(weight) > 1 for _, _, weight in edges),
            'communities': len(sizes),
            'largest_community': max(sizes, default=0),
            'within_density': within / max(within_capacity, 1),
            'between_density': (len(edges) - within) / max(total_capacity - within_capacity, 1),
        })
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, nargs='+', default=[200, 500])
    parser.add_argument('--seeds', type=int, nargs='+', default=[1234, 2345, 3456])
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    data = Path('data/paper_candidates/DEV_TEST/SBM')
    with (data / 'TEST_graphs_SBM.pickle').open('rb') as file:
        reference = pickle.load(file)

    with (output / 'metrics.jsonl').open('w') as log:
        for variant in ('higen', 'higen_m'):
            variant_dir = output / variant
            variant_dir.mkdir()
            with track_run('checkpoint_diagnostic', variant_dir, {'dataset': 'SBM', 'variant': variant}) as tracking:
                for epoch in args.epochs:
                    for seed in args.seeds:
                        sample_dir = variant_dir / f'epoch-{epoch}-seed-{seed}'
                        config = get_config(
                            f'configs/debug_paper_SBM_{variant}_batch2.yaml',
                            exp_dir=str(output), is_test=True, tag=str(sample_dir), gpu=0,
                            test_model_name=str(epoch),
                        )
                        config.train.is_resume = False
                        config.test.is_vis = False
                        runner = HiGeN_Runner(config)
                        np.random.seed(seed)
                        torch.manual_seed(seed)
                        try:
                            if variant == 'higen' and epoch == args.epochs[0]:
                                ordered_train = sorted(
                                    zip(runner.file_names_train, runner.graphs_train),
                                    key=lambda entry: int(Path(entry[0]).stem.split('_')[-1]),
                                )
                                indices = np.random.default_rng(seed).choice(len(ordered_train), len(reference), replace=False)
                                real = [ordered_train[index][1][0].to_networkx() for index in indices]
                                baseline = dict(evaluate(reference, real, STATS))
                                log.write(json.dumps({'seed': seed, 'kind': 'train_vs_test', **baseline}) + '\n')
                                log.flush()
                            runner.test()
                        finally:
                            runner.writer.close()
                        with lzma.open(sample_dir / f'gen_graphs_epoch_{epoch:07d}.pickle.xz', 'rb') as file:
                            graphs = [hierarchy[-1] for hierarchy in pickle.load(file)]
                        if len(graphs) != len(reference) or any(graph is None for graph in graphs):
                            raise ValueError('Expected one generated graph per reference graph')
                        scores = dict(evaluate(reference, graphs, STATS))
                        structure = leaf_statistics(graphs)
                        row = {'variant': variant, 'epoch': epoch, 'seed': seed, **scores, **structure}
                        log.write(json.dumps(row) + '\n')
                        log.flush()
                        print(row, flush=True)
                        if tracking is not None:
                            tracking.log({'epoch': epoch, 'seed': seed, **scores, **structure})


if __name__ == '__main__':
    main()
