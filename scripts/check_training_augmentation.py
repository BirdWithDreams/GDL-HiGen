"""Train one augmented CPU step, reload its checkpoint and generate one graph."""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from higen_runner import HiGeN_Runner
from model_higen import Graph_Gen_MultiLevels
from utils.arg_helper import get_config
from utils.graph_helper import HG
from utils.higen_data import HigenData


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/higen_Enz_confirmatory_bfsdc.yaml')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)
    config = get_config(args.config, exp_dir=str(output / 'run'), tag='diagnostic', gpu=-1)
    if config.model.is_connected_graph or config.dataset.is_overwrite_precompute:
        raise ValueError('Requires false connectivity and fixed cached splits')
    config.use_amp = False
    config.dataset.within_community_augmentation_seed = 9101
    runner = HiGeN_Runner(config)
    try:
        dataset = HigenData(config, runner.file_names_train[:1], 1, tag='train')
        dataset.set_epoch(1)
        item = dataset[0]
        batch = dataset.to_device(dataset.collate_fn([item]), 'cpu')
        model = Graph_Gen_MultiLevels(config).to('cpu')
        optimizer = torch.optim.Adam(model.parameters(), lr=config.train.lr, weight_decay=config.train.wd)
        model.train()
        optimizer.zero_grad()
        loss = model(batch)
        if not bool(torch.isfinite(loss).all()):
            raise ValueError('Nonfinite loss')
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        if not gradients or not all(bool(torch.isfinite(g).all()) for g in gradients):
            raise ValueError('Missing or nonfinite gradients')
        optimizer.step()
        checkpoint = output / 'checkpoint.pth'
        torch.save(model.state_dict(), checkpoint)
        restored = Graph_Gen_MultiLevels(config).to('cpu')
        with torch.serialization.safe_globals([torch.nn.parameter.UninitializedParameter,
                                                torch.nn.parameter.UninitializedBuffer]):
            restored.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        restored.eval()
        generated = []
        with torch.no_grad():
            for levels, nodes, edges, num_edges in runner.stat_HG_pmf.sample2(n_sample=1, leaf_edge_weight=1):
                root = HG.make_root_graph(n_levels=levels, num_leafnodes=nodes,
                                          sum_leafedges=edges, num_leafedges=num_edges, hg_name='augmentation_check')
                generated.extend(restored.generate([root]))
        if len(generated) != 1 or generated[0][-1] is None or generated[0][-1].num_nodes == 0:
            raise ValueError('Generation did not produce one nonempty graph')
        if any(not bool(torch.isfinite(level.edge_weight).all()) for level in generated[0] if level is not None):
            raise ValueError('Generated graph contains nonfinite edge weights')
        result = {'status': 'passed', 'scope': 'one graph, one optimization step and one generated graph; no quality evaluation',
                  'training_seed': 1234, 'augmentation_seed': 9101, 'epoch': 1,
                  'input': str(Path(dataset.file_names[0]).resolve()), 'loss': float(loss.detach()),
                  'gradients': len(gradients), 'generated_graphs': len(generated),
                  'generated_leaf_nodes': int(generated[0][-1].num_nodes),
                  'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
        (output / 'report.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result, indent=2))
    finally:
        runner.writer.close()


if __name__ == '__main__':
    main()
