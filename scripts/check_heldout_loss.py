"""Diagnostic only: inspect validation prefix coverage and repeated checkpoint loss.

This does not compute graph NLL; it runs the original normalized training objective.
"""
import argparse
import hashlib
import json
import math
import pickle
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from evaluation_audit import audit_splits
from heldout_raw_terms import capture_raw_terms
from higen_runner import HiGeN_Runner
from model_higen import Graph_Gen_MultiLevels
from utils.arg_helper import get_config
from utils.higen_data import HigenData
from utils.train_helper import load_model


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize_item(item, hierarchy):
    levels = []
    for level, (parts, biparts, _) in enumerate(item):
        graph = hierarchy[level]
        if graph is None:
            levels.append(None)
            continue
        expected = {(int(part.part_id), position + 1)
                    for part in graph.part_ls for position in range(part.num_nodes)}
        observed = [(int(part.part_id), int(part.num_nodes)) for part in parts]
        if len(observed) != len(set(observed)) or not set(observed).issubset(expected):
            raise ValueError('Duplicate or unexpected prefix positions')
        for part in parts:
            if not torch.isfinite(part.label).all():
                raise ValueError('Non-finite part labels')
        levels.append({'expected_prefixes': len(expected), 'retained_prefixes': len(observed),
                       'omitted_prefixes': [list(x) for x in sorted(expected - set(observed))],
                       'part_candidate_edges': sum(int(x.edge_index_aug.shape[1]) for x in parts),
                       'bipartite_samples': len(biparts),
                       'bipartite_candidate_edges': sum(int(x.edge_index_aug.shape[1]) for x in biparts)})
    return levels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', required=True, help='New JSON path')
    p.add_argument('--graphs', type=int, default=2, help='Number of validation graphs')
    p.add_argument('--seed', type=int, default=1234)
    a = p.parse_args()
    output = Path(a.output)
    if output.exists() or a.graphs < 1:
        p.error('Output must be new and graph count positive')
    torch.set_num_threads(4)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    with tempfile.TemporaryDirectory(prefix='higen-heldout-') as temp:
        config = get_config(a.config, exp_dir=temp, tag='diagnostic', gpu=-1)
        if config.train.is_resume or config.dataset.is_overwrite_precompute:
            raise ValueError('Input must disable resume and precompute overwrite')
        if config.model.is_connected_graph or config.model.to_joint_aug_bp.lower() != 'all':
            raise ValueError('Diagnostic only supports false connectivity and joint bipartites')
        config.train.batch_size = 1
        config.dataset.num_subgraph_batch = 100000
        config.use_amp = False
        runner = HiGeN_Runner(config)
        try:
            root = Path(config.dataset.data_path) / config.dataset.name
            split = audit_splits({'train': runner.graphs_train, 'dev': runner.graphs_dev,
                                  'test': runner.graphs_test}, root / 'split_manifest.json')
            files = runner.file_names_dev[:a.graphs]
            dataset = HigenData(config, files, len(files), tag='dev')
            model = Graph_Gen_MultiLevels(config).to('cpu')
            load_model(model, a.checkpoint, 'cpu')
            model.eval()
            results = []
            for idx, file in enumerate(files):
                with open(file, 'rb') as handle:
                    hgs = pickle.load(handle)
                if len(hgs) != 1:
                    raise ValueError('Diagnostic expects one cached ordering')
                item = dataset[idx]
                coverage = summarize_item(item, hgs[0])
                def evaluate():
                    # Rebuild because the model and collator modify batch objects.
                    batch = dataset.to_device(dataset.collate_fn([dataset[idx]]), 'cpu')
                    with torch.no_grad(), capture_raw_terms(model) as raw:
                        levels = [model.graph_gen_levels[i].forward(*batch[i])
                                  for i in range(model.num_levels)]
                    return ([None if x[0] is None else [float(v.item()) for v in x] for x in levels], raw)
                (first, first_raw), (second, second_raw) = evaluate(), evaluate()
                for level in first + second:
                    if level is not None and not all(math.isfinite(x) for x in level):
                        raise ValueError('Non-finite returned level loss')
                if first != second or first_raw != second_raw:
                    raise ValueError(f'Repeated evaluation differs for graph {idx}')
                results.append({'graph_id': str(hgs[0][-1].id), 'coverage': coverage,
                                'level_losses_total_part_bipart': first,
                                'pre_normalization_terms': first_raw})
            report = {'scope': 'Validation diagnostic; original normalized objective, not graph NLL',
                      'limitations': ['Captured pre-normalization NLL can still hide non-finite earlier intermediates',
                                      'Omitted prefixes and bipartite/count/root terms require further analysis',
                                      'Batch composition and true likelihood correspondence not verified'],
                      'config_sha256': digest(a.config), 'checkpoint_sha256': digest(a.checkpoint),
                      'checkpoint': str(Path(a.checkpoint).resolve()), 'seed': a.seed,
                      'split': split, 'graphs': results}
            output.write_text(json.dumps(report, indent=2) + '\n')
        finally:
            runner.writer.close()
    print(f'Diagnostic written to {output}')


if __name__ == '__main__':
    main()
