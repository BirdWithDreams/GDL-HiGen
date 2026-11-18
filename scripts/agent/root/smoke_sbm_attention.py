"""Exercise masked SBM training, validation and both generation paths on CUDA.

This is an integration smoke test, not a performance experiment.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from higen_runner import HiGeN_Runner
from model_higen import Graph_Gen_MultiLevels, HG
from utils.arg_helper import get_config
from utils.higen_data import HigenData
from utils.train_helper import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    results = []
    for width in (64, 128):
        output = args.output / f'width-{width}'
        output.mkdir()
        raw = yaml.safe_load(Path('configs/paper_candidate_SBM_higen.yaml').read_text())
        for key in ('hidden_dim', 'embedding_dim', 'hidden_dim_gps'):
            raw['model'][key] = width
        raw['model']['mask_bipart_attention'] = True
        raw['train'].update(max_epoch=1, batch_size=2, snapshot_epoch=1, is_resume=False)
        raw['test']['is_vis'] = False
        config_path = output / 'smoke.yaml'
        config_path.write_text(yaml.safe_dump(raw, sort_keys=False))
        config = get_config(str(config_path), exp_dir=str(output / 'models'), gpu=0)
        config.use_amp = False
        config.verbose = 0
        assert config.gt.dim_hidden == config.gt.dim_inner == width
        assert config.gt.layer_type == 'CustomGatedGCN+BiasedTransformer'
        assert config.model.layer_type_gps == config.gt.layer_type
        assert config.model.hidden_dim == config.model.embedding_dim == width
        assert config.dataset.holdout_validation and not config.dataset.is_overwrite_precompute
        np.random.seed(1234)
        torch.manual_seed(1234)
        runner = HiGeN_Runner(config)
        runner.stat_HG_pmf.compute_stat_of_degree(runner.graphs_train)
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        # The real training loop rejects non-finite losses and gradients.
        runner.train()
        torch.cuda.synchronize()
        row = {'width': width, 'mask_bipart_attention': True, 'epochs': 1,
               'graphgps_layer_type': config.gt.layer_type,
               'train_graphs': runner.num_train, 'train_seconds': time.perf_counter()-start,
               'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated()}
        model = Graph_Gen_MultiLevels(config).to(config.device)
        load_model(model, Path(config.save_dir) / 'model_snapshot_0000001.pth', config.device)
        model.eval()
        mask_calls = []

        def check_generation_mask(module, inputs):
            bias = inputs[0].get('attn_bias')
            assert module.GNN_model.global_model_type == 'BiasedTransformer'
            assert bias is not None and bias.dtype == torch.bool
            assert not bias.all(dim=-1).any(), 'Fully blocked attention query'
            mask_calls.append(bool(bias.any()))

        handles = [level.gnn_aug_bipart.register_forward_pre_hook(check_generation_mask)
                   for level in model.graph_gen_levels]
        dataset = HigenData(config, runner.file_names_dev, len(runner.file_names_dev), tag='validation')
        loader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=False,
                                             collate_fn=dataset.collate_fn)
        losses = []
        with torch.no_grad():
            for batch in loader:
                value = model(dataset.to_device(batch, config.device))
                assert torch.isfinite(value), 'Non-finite validation objective'
                losses.append(float(value))
            row['validation_objective'] = float(np.mean(losses))
            row['generation'] = []
            for mode in ('all', 'ar'):
                mask_calls.clear()
                config.model.to_joint_aug_bp = mode
                np.random.seed(1234)
                torch.manual_seed(1234)
                roots = runner.stat_HG_pmf.sample2(3)
                graphs = []
                for index, (levels, nodes, weight, edges) in enumerate(roots):
                    root = HG.make_root_graph(num_leafnodes=nodes, sum_leafedges=weight,
                             num_leafedges=edges, n_levels=levels, hg_name=f'smoke-{index}').to(config.device)
                    graph = model.generate([root])[0].to_networkx(level='all')[-1]
                    assert len(graph) > 0, 'Empty generated graph'
                    graphs.append({'nodes': len(graph), 'edges': graph.number_of_edges()})
                assert mask_calls, f'No bipartite generation exercised for {mode}'
                row['generation'].append({'mode': mode, 'graphs': graphs,
                    'masked_bipart_calls': len(mask_calls),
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
