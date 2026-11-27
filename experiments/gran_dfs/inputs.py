"""Audit DFS sequences for the exact existing BFSDC graph split."""
import argparse
from pathlib import Path

import numpy as np

from experiments.gran_7layer.backends import read_arm
from experiments.gran_7layer.inputs import ROOT, digest, write_json
from experiments.gran_7layer.run_study import DEFAULT_INPUTS, verify_inputs
from experiments.gran_dfs.ordering import hash_adjacency, reordered


def prepare(inputs, output):
    verify_inputs(inputs)
    arm = inputs / 'bfsdc'
    inventory, arrays = read_arm(arm)
    manifest = {'inputs': str(inputs), 'arm': str(arm), 'split_seed': 1234,
                'method': 'largest-degree root within each component; DFS neighbors in ascending BFSDC index',
                'source_inputs_sha256': digest(inputs / 'inputs.json'),
                'source_ordered_graphs_sha256': digest(arm / 'ordered_graphs.json'),
                'split_audit_sha256': digest(inputs / 'split_audit.json'), 'splits': {}}
    for split, graphs in arrays.items():
        records = {}
        for path, adjacency in graphs.items():
            new, order = reordered(adjacency)
            inverse = np.argsort(order)
            if not np.array_equal(new[np.ix_(inverse, inverse)], adjacency):
                raise ValueError(f'Graph structure changed for {path}')
            records[path] = {'id': inventory[split][path]['id'], 'old_indices_in_dfs_order': order.tolist(),
                             'ordered_adjacency_sha256': hash_adjacency(new),
                             'changes_ordered_adjacency': bool(not np.array_equal(adjacency, new))}
        manifest['splits'][split] = records
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'dfs_manifest.json', manifest)
    print('Prepared DFS ordering for', sum(map(len, manifest['splits'].values())), 'graphs.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=DEFAULT_INPUTS)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.inputs.resolve(), args.output.resolve())


if __name__ == '__main__':
    main()
