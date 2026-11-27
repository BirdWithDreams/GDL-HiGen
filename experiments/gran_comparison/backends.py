"""CPU training and sampling adapters for the existing HiGen and author GRAN models."""
import json
import lzma
import math
import os
from pathlib import Path
import pickle
import random

from easydict import EasyDict
import networkx as nx
import numpy as np
import torch
import yaml

from experiments.gran_comparison.inputs import (
    HERE, SPLITS, adjacency_hash, leaf_adjacency, load_graph, write_json,
)
from experiments.gran_comparison.vendor.gran_data import GRANData
from experiments.gran_comparison.vendor.gran_model import GRANMixtureBernoulli

BATCH_SIZE = 8
THREADS = 4


class SuppliedOrderGRANData(GRANData):
    """Bypass the canonical sorting and keep upstream subgraphs and collation."""

    def _get_graph_data(self, adjacency):
        return [adjacency]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def read_arm(arm):
    cache = arm / 'enzyme'
    ordered = json.loads((arm / 'ordered_graphs.json').read_text())
    result = {}
    for split in SPLITS:
        entries = {}
        # Match HiGen's cache enumeration and verify it against the declared inventory.
        for path in (cache / f'model_higen_{split}_BFSDC_precompute').glob('*.p'):
            relative = str(path.relative_to(cache))
            entry = ordered[split][relative]
            graph = load_graph(path)
            adjacency = leaf_adjacency(graph)
            if (str(graph[-1].id) != entry['id'] or len(adjacency) != entry['nodes']
                    or adjacency_hash(adjacency) != entry['adjacency_sha256']):
                raise ValueError(f'Ordered leaf differs from prepared input: {path}')
            entries[relative] = adjacency
        if set(entries) != set(ordered[split]):
            raise ValueError(f'Graph inventory differs: {arm} {split}')
        result[split] = entries
    return ordered, result


def gran_config(out, seed, train_arrays):
    config = EasyDict(yaml.safe_load((HERE / 'config.yaml').read_text()))
    config.seed = seed
    config.dataset.data_path = str(out)
    config.model.max_num_nodes = max(map(len, train_arrays))
    return config


def train_gran(arm, output, seed, epochs, checkpoint_every):
    ordered, arrays = read_arm(arm)
    train_arrays = list(arrays['train'].values())
    config = gran_config(output, seed, train_arrays)
    model_dir = output / 'checkpoints'
    model_dir.mkdir()
    recorded_config = yaml.safe_load((HERE / 'config.yaml').read_text())
    recorded_config['model']['max_num_nodes'] = config.model.max_num_nodes
    recorded_config['train'].update(seed=seed, batch_size=BATCH_SIZE, epochs=epochs,
                                    checkpoint_every=checkpoint_every, device='cpu', optimizer='Adam')
    (output / 'runtime_config.yaml').write_text(yaml.safe_dump(recorded_config, sort_keys=False))
    order = {split: [{'file': str(arm / 'enzyme' / relative), 'id': ordered[split][relative]['id']}
                     for relative in arrays[split]] for split in SPLITS}
    write_json(output / 'loaded_graph_order.json', {'device': 'cpu', 'splits': order})
    dataset = SuppliedOrderGRANData(config, train_arrays)
    loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                                        collate_fn=dataset.collate_fn, num_workers=0)
    model = GRANMixtureBernoulli(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.train.lr, weight_decay=config.train.wd)
    for epoch in range(1, epochs + 1):
        total, seen = 0., 0
        for (batch,) in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = model(batch)
            if not bool(torch.isfinite(loss)):
                raise ValueError(f'Nonfinite GRAN objective at epoch {epoch}')
            loss.backward()
            optimizer.step()
            n = len(batch['num_nodes_gt'])
            total += float(loss.detach()) * n
            seen += n
        if seen != len(dataset):
            raise ValueError('GRAN did not visit every training graph')
        print(f'GRAN epoch {epoch}/{epochs} loss={total / seen:.6f} graphs={seen}', flush=True)
        if epoch % checkpoint_every == 0:
            torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'step': epoch},
                       model_dir / f'model_snapshot_{epoch:07}.pth')


def train_higen(arm, output, seed, epochs, checkpoint_every):
    from higen_runner import HiGeN_Runner
    from utils.arg_helper import edict2dict, get_config
    from utils.logger import setup_logging

    raw = yaml.safe_load((arm / 'config.yaml').read_text())
    raw['seed'] = seed
    raw['train'].update(max_epoch=epochs, snapshot_epoch=checkpoint_every, batch_size=BATCH_SIZE)
    raw['test']['is_vis'] = False
    path = output / 'input.yaml'
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    # HiGen writes the actual file enumeration used by its normal loader.
    os.environ['HIGEN_LOADED_GRAPH_ORDER'] = str(output / 'loaded_graph_order.json')
    config = get_config(str(path), exp_dir=str(output), tag='checkpoints', gpu=-1)
    config.use_amp = False
    (output / 'runtime_config.yaml').write_text(yaml.safe_dump(edict2dict(config)))
    setup_logging('INFO', str(output / 'train_detail.log'))
    try:
        runner = HiGeN_Runner(config)
        try:
            runner.train()
        finally:
            runner.writer.close()
        with (output / 'checkpoints/train_stats.p').open('rb') as stream:
            stats = pickle.load(stream)
        expected_steps = epochs * math.ceil(runner.num_train / BATCH_SIZE)
        if len(stats['train_step']) != expected_steps or not np.isfinite(stats['train_loss']).all():
            raise ValueError('HiGen recorded missing training updates or a nonfinite objective')
    finally:
        os.environ.pop('HIGEN_LOADED_GRAPH_ORDER', None)


def gran_generate(arm, model_path, seed, count, out):
    from utils.train_helper import load_model

    _, arrays = read_arm(arm)
    train = list(arrays['train'].values())
    config = gran_config(out, seed, train)
    model = GRANMixtureBernoulli(config)
    load_model(model, str(model_path), 'cpu')
    model.eval()
    pmf = np.bincount([len(matrix) for matrix in train])[1:].astype(np.float64)
    pmf /= pmf.sum()
    graphs = []
    with torch.inference_mode():
        for _ in range(count):
            adj, = model({'is_sampling': True, 'batch_size': 1, 'num_nodes_pmf': pmf})
            graphs.append(nx.from_numpy_array(adj.numpy()))
    return graphs


def higen_generate(arm, model_path, seed, count, out):
    from higen_runner import HiGeN_Runner
    from utils.arg_helper import get_config

    raw = yaml.safe_load((arm / 'config.yaml').read_text())
    raw['seed'] = seed
    raw['test'].update(is_vis=False, num_test_gen=count, batch_size=1, test_model_dir=str(out))
    input_path = out / 'input.yaml'
    input_path.write_text(yaml.safe_dump(raw, sort_keys=False))
    epoch = int(model_path.stem.rsplit('_', 1)[1])
    config = get_config(str(input_path), exp_dir=str(out), is_test=True, tag='native', gpu=-1,
                        test_model_name=str(epoch))
    config.test.test_model_dir = str(model_path.parent)
    config.train.is_resume = False
    config.use_amp = False
    runner = HiGeN_Runner(config)
    try:
        runner.test(save_graphs=True)
    finally:
        runner.writer.close()
    sample = out / 'native' / f'gen_graphs_epoch_{epoch:07}.pickle.xz'
    with lzma.open(sample, 'rb') as stream:
        native = pickle.load(stream)
    return [record[-1] if record is not None and len(record) else None for record in native]
