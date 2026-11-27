"""Check the supervised prefixes consumed by the actual loaders."""
from pathlib import Path

import numpy as np
import torch

from experiments.gran_comparison.backends import SuppliedOrderGRANData, gran_config, seed_all
from experiments.gran_comparison.inputs import ORDERS, leaf_adjacency, load_graph, write_json


def gran_targets(adjacency, output, seed):
    dataset = SuppliedOrderGRANData(gran_config(output, seed, [adjacency]), [adjacency])
    item, = dataset[0]
    rows = [size - 1 for size in item['subgraph_size']]
    expected = np.concatenate([adjacency[row, :row + 1] for row in rows])
    if not np.array_equal(item['adj'][0], np.tril(adjacency, k=-1)) or not np.array_equal(item['label'], expected):
        raise ValueError('GRAN prefix targets disagree with supplied ordered adjacency')
    return item['label'].tolist(), rows


def higen_targets(config, path, hierarchy, adjacency):
    from utils.higen_data import HigenData

    item = HigenData(config, [str(path)], 1, tag='train')[0]
    targets = []
    for part in item[-1][0]:
        offset = int(hierarchy[-1].part_start_dict[int(part.part_id)])
        edges = part.edge_index_aug.detach().cpu().numpy()
        expected = adjacency[edges[0] + offset, edges[1] + offset]
        if not np.array_equal(part.label.detach().cpu().numpy(), expected):
            raise ValueError('HiGen leaf targets disagree with shared ordered adjacency')
        targets.append(part.label.tolist())
    return targets


def verify_targets(inputs, output, seed):
    from higen_runner import HiGeN_Runner
    from utils.arg_helper import get_config

    output.mkdir(parents=True, exist_ok=False)
    seed_all(seed)
    baseline = inputs / 'bfsdc'
    config = get_config(str(baseline / 'config.yaml'), exp_dir=str(output), tag='higen_runtime', gpu=-1)
    config.use_amp = False
    config.dataset.num_subgraph_batch = 1000
    runner = HiGeN_Runner(config)
    base_cache = baseline / 'enzyme'
    report = {}
    try:
        for order, permutation_seed in ORDERS.items():
            if permutation_seed is None:
                continue
            other_cache = inputs / order / 'enzyme'
            # For each ordering seed, find a real graph whose leaf labels change in both backends.
            for name in sorted(Path(path).relative_to(base_cache) for path in runner.file_names_train):
                base = load_graph(base_cache / name)
                other = load_graph(other_cache / name)
                a, b = leaf_adjacency(base), leaf_adjacency(other)
                if np.array_equal(a, b):
                    continue
                gran_a, rows_a = gran_targets(a, output / order / name.stem / 'base', seed)
                gran_b, rows_b = gran_targets(b, output / order / name.stem / 'reordered', seed)
                hi_a = higen_targets(config, base_cache / name, base, a)
                hi_b = higen_targets(config, other_cache / name, other, b)
                if gran_a != gran_b and hi_a != hi_b:
                    if rows_a != rows_b:
                        raise ValueError('GRAN selected different prefixes for the same graph and sample seed')
                    report[order] = {'id': str(base[-1].id), 'seed': permutation_seed,
                                     'gran_prefixes': rows_a, 'gran_targets_changed': True,
                                     'higen_leaf_targets_changed': True}
                    break
            if order not in report:
                raise ValueError(f'No changed leaf targets found in both training loaders: {order}')
    finally:
        runner.writer.close()
    write_json(output / 'targets.json', report)
    return report
