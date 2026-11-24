"""Local smoke check of the backbone-ablation arms on SBM (not a performance experiment).

For each arm: one training epoch with batch size 2 (the real loop rejects non-finite
losses and gradients), the validation objective, and generation in both bipartite
modes, checking that GRIT receives the community mask when it is enabled.
W&B is not used. Run from the repository root:

    .venv/Scripts/python.exe scripts/agent/exp/backbone-ablation/smoke_backbones.py --output <new dir>
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import yaml

from higen_runner import HiGeN_Runner
from model_higen import Graph_Gen_MultiLevels, HG
from utils.arg_helper import get_config
from utils.higen_data import HigenData
from utils.train_helper import load_model

ARMS = {
    'graphgps': 'configs/paper_candidate_SBM_higen.yaml',
    'grit': 'configs/ablation_backbone/SBM_higen_grit.yaml',
    'gatedgcnplus': 'configs/ablation_backbone/SBM_higen_gatedgcnplus.yaml',
}


def count(module):
    return sum(p.numel() for p in module.parameters()
               if not isinstance(p, torch.nn.parameter.UninitializedParameter))


def uninitialized(module):
    return [n for n, p in module.named_parameters()
            if isinstance(p, torch.nn.parameter.UninitializedParameter)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--arms', nargs='+', default=list(ARMS))
    parser.add_argument('--width', type=int, default=None, help='Override all widths (memory)')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    # Same backend settings as main.py; the memory-efficient SDPA kernel gives
    # non-finite GraphGPS gradients with the masked attention.
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    results = []
    for arm in args.arms:
        output = args.output / arm
        output.mkdir()
        raw = yaml.safe_load((ROOT / ARMS[arm]).read_text())
        if args.width:
            for key in ('hidden_dim', 'embedding_dim', 'hidden_dim_gps'):
                raw['model'][key] = args.width
        raw['train'].update(max_epoch=1, batch_size=2, snapshot_epoch=1, is_resume=False)
        raw['test']['is_vis'] = False
        config_path = output / 'smoke.yaml'
        config_path.write_text(yaml.safe_dump(raw, sort_keys=False))
        config = get_config(str(config_path), exp_dir=str(output / 'models'), gpu=0)
        config.use_amp = False
        config.verbose = 0
        np.random.seed(1234)
        torch.manual_seed(1234)
        runner = HiGeN_Runner(config)
        runner.stat_HG_pmf.compute_stat_of_degree(runner.graphs_train)
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        runner.train()
        torch.cuda.synchronize()
        row = {'arm': arm, 'config': ARMS[arm], 'context_parent': config.model.context_parent,
               'gnn_aug_bipart': config.model.gnn_aug_bipart, 'gt_layer_type': config.gt.layer_type,
               'mask_bipart_attention': config.model.get('mask_bipart_attention'),
               'width': config.gt.dim_hidden, 'layers': config.gt.layers,
               'train_seconds': time.perf_counter() - start,
               'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated()}

        model = Graph_Gen_MultiLevels(config).to(config.device)
        load_model(model, Path(config.save_dir) / 'model_snapshot_0000001.pth', config.device)
        model.eval()
        bipart_types = {type(lv.gnn_aug_bipart.GNN_model).__name__ for lv in model.graph_gen_levels}
        row['bipart_model_classes'] = sorted(bipart_types)
        mask_calls = []

        def check_mask(module, inputs):
            bias = inputs[0].get('attn_bias')
            if config.model.get('mask_bipart_attention'):
                assert bias is not None and bias.dtype == torch.bool
                assert not bias.all(dim=-1).any(), 'Fully blocked attention query'
                mask_calls.append(bool(bias.any()))
            else:
                assert bias is None
                mask_calls.append(False)

        handles = [lv.gnn_aug_bipart.register_forward_pre_hook(check_mask) for lv in model.graph_gen_levels]
        dataset = HigenData(config, runner.file_names_dev, len(runner.file_names_dev), tag='validation')
        loader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=False, collate_fn=dataset.collate_fn)
        with torch.no_grad():
            losses = []
            for batch in loader:
                value = model(dataset.to_device(batch, config.device))
                assert torch.isfinite(value), 'Non-finite validation objective'
                losses.append(float(value))
            row['validation_objective'] = float(np.mean(losses))
            level = model.graph_gen_levels[-1]
            row['parameters'] = {'total': count(model), 'bipart_backbone': count(level.gnn_aug_bipart),
                                 'parent_backbone_leaf_level': count(level.gnn_parent_mdl),
                                 'uninitialized_after_validation': uninitialized(model)}
            row['generation'] = []
            for mode in ('all', 'ar'):
                mask_calls.clear()
                config.model.to_joint_aug_bp = mode
                np.random.seed(1234)
                torch.manual_seed(1234)
                graphs = []
                for index, (levels, nodes, weight, edges) in enumerate(runner.stat_HG_pmf.sample2(2)):
                    root = HG.make_root_graph(num_leafnodes=nodes, sum_leafedges=weight, num_leafedges=edges,
                                              n_levels=levels, hg_name=f'smoke-{index}').to(config.device)
                    graph = model.generate([root])[0].to_networkx(level='all')[-1]
                    assert len(graph) > 0, 'Empty generated graph'
                    graphs.append({'nodes': len(graph), 'edges': graph.number_of_edges()})
                assert mask_calls, f'No bipartite generation exercised for {mode}'
                row['generation'].append({'mode': mode, 'graphs': graphs, 'bipart_calls': len(mask_calls),
                                          'nontrivial_mask_calls': sum(mask_calls)})
        for handle in handles:
            handle.remove()
        results.append(row)
        (args.output / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
        print(json.dumps(row), flush=True)
        del model, runner, dataset, loader
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
