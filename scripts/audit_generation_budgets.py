"""Inspect saved diagnostic hierarchies for parent/child weight agreement."""
import argparse
import json
import pickle
from pathlib import Path

import torch


def compare_blocks(parent, leaf, sizes):
    """Compare parent adjacency weights with corresponding child blocks."""
    if parent.shape != (len(sizes), len(sizes)) or leaf.shape != (sum(sizes), sum(sizes)):
        raise ValueError('Parent, leaf and partition sizes do not agree')
    offsets = [0]
    for size in sizes:
        offsets.append(offsets[-1] + size)
    parts, biparts = [], []
    for i in range(len(sizes)):
        child = torch.tril(leaf[offsets[i]:offsets[i+1], offsets[i]:offsets[i+1]]).sum().item()
        budget = parent[i, i].item()
        parts.append({'part': i, 'parent_weight': budget, 'child_weight': child})
        for j in range(i):
            child = leaf[offsets[i]:offsets[i+1], offsets[j]:offsets[j+1]].sum().item()
            biparts.append({'parts': [i, j], 'parent_weight': parent[i, j].item(),
                            'child_weight': child})
    return parts, biparts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='Trusted saved HG pickle')
    parser.add_argument('--output', type=Path, required=True, help='New JSON report')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists')
    with args.input.open('rb') as handle:
        graphs = pickle.load(handle)
    result = {'input': str(args.input), 'graphs': []}
    for index, hg in enumerate(graphs):
        if hg[-2] is None:
            result['graphs'].append({'index': index, 'status': 'single-level; not checked'})
            continue
        parent, leaf = hg[-2], hg[-1]
        parts = parent.child_part
        if [int(p.part_id) for p in parts] != list(range(parent.num_nodes)):
            raise ValueError(f'Unexpected parent/part ordering in graph {index}')
        parent_adj, leaf_adj = parent.adj(is_weighted=True), leaf.adj(is_weighted=True)
        part_checks, bipart_checks = compare_blocks(parent_adj, leaf_adj, [p.num_nodes for p in parts])
        result['graphs'].append({'index': index, 'parent_total': torch.tril(parent_adj).sum().item(),
                                 'leaf_total': torch.tril(leaf_adj).sum().item(),
                                 'recorded_input_leaf_budget': int(parent.sum_leafedges),
                                 'all_parts_completed': all(bool(p.is_completed) for p in parts),
                                 'parts': part_checks, 'biparts': bipart_checks})
    with args.output.open('x') as handle:
        json.dump(result, handle, indent=2)


if __name__ == '__main__':
    main()
