"""Evaluate HiGen-m (32k and 96k checkpoints) with without-replacement leaf sampling fixes.

Tests whether eliminating the integer edge-weight stacking (>1 weight on a single binary edge) at
the leaf level of HiGen-m recovers binary graph generation quality without retraining:
  - released:   original HiGen-m generation (multinomial with replacement, mode/best-of-100)
  - bin_leaf:   gen_completion='NumEdgesBinLeaf_NumEdgesBinLeaf_mode' (clamps edge weights >=1 to 1,
                and counts only binary weight toward remaining_weight so budget isn't wasted)
  - no_replace: samples min(cutset_weight, num_candidates) distinct edges without replacement using
                torch.multinomial(prob_edges, k, replacement=False) at the leaf level.
"""
import argparse
import json
from pathlib import Path
import random
import sys
import time
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch
import yaml

from higen_runner import HiGeN_Runner
from model_higen import Graph_Gen_MultiLevels
from utils.arg_helper import get_config
from utils.graph_helper import HG, PMF_stat_HG
from utils.higen_data import HigenData
from utils.loss import binomial_sampler, multinomial_sampler
from utils.nn import split_then_pad
from utils.sbm_monitor import MMDReference, graph_features, graphs_from_files, isolated_evaluation, structure
from generate_local import load_weights


def patch_leaf_without_replacement(model, mode='no_replace'):
    """Monkey-patch leaf level Edge_Link_Prediction to sample binary edges without replacement."""
    leaf_part = model.graph_gen_levels[-1].link_pred_part
    leaf_bp = model.graph_gen_levels[-1].link_pred_bp

    orig_part = leaf_part.get_loss_gen_part

    def patched_part(g_batch, parent_graph, to_gen=False):
        if not to_gen:
            return orig_part(g_batch, parent_graph, to_gen=False)
        _h_aug_edges = leaf_part.node2edge_attr(
            g_batch.x[g_batch.edge_index_aug[0, :], :],
            g_batch.x[g_batch.edge_index_aug[1, :], :], is_bp=False)
        link_aug_attr, graph_aug_attr, link_aug_cntx, _, link_attr_bn_level, alpha_level = \
            leaf_part.get_aug_part_attributes(g_batch=g_batch, h_aug_edges=_h_aug_edges, parent_graph=parent_graph)
        (theta_bn, theta_self), theta_mn, log_alpha, is_logit_bn, is_logit_mn = leaf_part.model_linkpred.forward(
            link_aug_attr, graph_aug_attr, link_aug_cntx, g_batch=g_batch,
            alpha_level=alpha_level, link_attr_bn_level=link_attr_bn_level,
            is_bipart=False, to_cache_out_NN=True, use_cache_out_NN=False)
        g_aug_set = Batch.to_data_list(g_batch)
        alpha_ls = [None] * len(g_aug_set)
        for i_g, g_aug in enumerate(g_aug_set):
            g_aug.is_completed = False if g_aug.remaining_weight >= 0 else True
            if g_aug.is_completed:
                continue
            _prob_alpha = F.softmax(log_alpha[i_g, :], -1)
            alpha = leaf_part._select_component(_prob_alpha)
            alpha_ls[i_g] = alpha
            prob_cutself = theta_bn[i_g, alpha]
            prob_cutself = torch.sigmoid(prob_cutself) if is_logit_bn == 'logit' else prob_cutself
            raw_draw = binomial_sampler(total_count=g_aug.remaining_weight, probs=prob_cutself,
                                        mode=leaf_part._probe_mode, n_sample=leaf_part._n_sample_best)
            if mode == 'no_replace_cap':
                # Cannot allocate more binary edges to preceding nodes than there are preceding nodes
                max_cand = max(0, int(g_aug.edge_index_aug.shape[1]) - int(leaf_part.is_connected_graph))
                raw_draw = torch.clamp(raw_draw, max=float(max_cand))
            g_aug.cutself_weight = raw_draw
            g_batch.cutself_weight[i_g] = g_aug.cutself_weight

        (_, theta_self), theta_mn, log_alpha, is_logit_bn, is_logit_mn = leaf_part.model_linkpred.forward(
            link_aug_attr, graph_aug_attr, link_aug_cntx, g_batch,
            alpha_level=alpha_level, link_attr_bn_level=link_attr_bn_level,
            is_bipart=False, to_cache_out_NN=False, use_cache_out_NN=True)
        Adj_pred_sp_ls = [None] * len(g_aug_set)
        for i_g, g_aug in enumerate(g_aug_set):
            if g_aug.is_completed:
                continue
            g_aug.self_weight = torch.tensor(0., device=leaf_part.config.device)
            Adj_pred_sp = torch.sparse_coo_tensor(
                indices=torch.stack([g_aug.num_nodes_aug_graph - 1, g_aug.num_nodes_aug_graph - 1], dim=0),
                values=g_aug.self_weight, size=(g_aug.num_nodes, g_aug.num_nodes)).coalesce()
            Adj_pred_sp_ls[i_g] = Adj_pred_sp
            g_aug.cutset_weight = g_aug.cutself_weight - g_aug.self_weight
            g_aug.cutset_weight += leaf_part.is_connected_graph if g_aug.num_nodes_aug_graph.item() > 1 else 0
            g_batch.cutset_weight[i_g] = g_aug.cutset_weight
            g_batch.self_weight[i_g] = g_aug.self_weight

        (_, _), theta_mn, log_alpha, is_logit_bn, is_logit_mn = leaf_part.model_linkpred.forward(
            link_aug_attr, graph_aug_attr, link_aug_cntx, g_batch,
            alpha_level=alpha_level, link_attr_bn_level=link_attr_bn_level,
            is_bipart=False, to_cache_out_NN=False, use_cache_out_NN=True)
        for i_g, g_aug in enumerate(g_aug_set):
            if g_aug.is_completed:
                continue
            alpha = alpha_ls[i_g]
            Adj_pred_sp = Adj_pred_sp_ls[i_g]
            actual_used = torch.tensor(0., device=leaf_part.config.device)
            if g_aug.cutset_weight > 0.:
                theta_mn_ = theta_mn.permute([1, 0, 2])[i_g, :, alpha]
                _prob_edges = leaf_part.model_linkpred.get_edge_prob(theta_mn_, dim=0, is_logit_mn=is_logit_mn)
                k = min(int(g_aug.cutset_weight.item()), len(_prob_edges))
                if mode in ('no_replace', 'no_replace_cap'):
                    probs_safe = _prob_edges.clamp(min=1e-12)
                    chosen = torch.multinomial(probs_safe, k, replacement=False) if k > 0 else torch.tensor([], dtype=torch.long, device=_prob_edges.device)
                    edge_val_pred = torch.zeros_like(_prob_edges)
                    edge_val_pred[chosen] = 1.
                elif mode == 'topk':
                    _, chosen = torch.topk(_prob_edges, k, sorted=False)
                    edge_val_pred = torch.zeros_like(_prob_edges)
                    edge_val_pred[chosen] = 1.
                actual_used = edge_val_pred.sum()
                Adj_pred_sp += torch.sparse_coo_tensor(indices=g_aug.edge_index_aug, values=edge_val_pred,
                                                       size=(g_aug.num_nodes, g_aug.num_nodes)).coalesce()
            Adj_orig_sp = torch.sparse_coo_tensor(indices=g_aug.edge_index_orig, values=g_aug.edge_weight_orig,
                                                  size=(g_aug.num_nodes, g_aug.num_nodes)).coalesce()
            Adj_sp = Adj_orig_sp + Adj_pred_sp
            Adj = Adj_sp.to_dense()
            Adj_uper = torch.tril(Adj, diagonal=-1).transpose(1, 0)
            Adj_lower = torch.tril(Adj, diagonal=-1 if leaf_part.no_self_edge else 0)
            Adj = Adj_lower + Adj_uper
            Adj_sp = Adj.to_sparse().coalesce()
            g_aug.edge_index = Adj_sp.indices().long()
            g_aug.edge_weight = Adj_sp.values()

            if mode == 'no_replace_cap':
                # Deduct actual binary edges used (minus the 1 reserved connected edge)
                deduct = torch.clamp(actual_used - (leaf_part.is_connected_graph if g_aug.num_nodes_aug_graph.item() > 1 else 0), min=0.)
                g_aug.remaining_weight -= deduct
            else:
                g_aug.remaining_weight -= g_aug.cutself_weight
            g_aug.is_completed = False if g_aug.remaining_weight > 0 else True
            g_aug.remaining_weight -= leaf_part.is_connected_graph
            g_aug_set[i_g] = g_aug
        return g_aug_set

    leaf_part.get_loss_gen_part = patched_part


def build_higen_m(arm_dir, data, workdir, vname):
    raw = yaml.safe_load((arm_dir / 'training.yaml').read_text())
    raw['dataset']['data_path'] = str(data)
    workdir.mkdir(parents=True, exist_ok=True)
    config_file = workdir / f'config-{vname}.yaml'
    config_file.write_text(yaml.safe_dump(raw, sort_keys=False))
    config = get_config(str(config_file), exp_dir=str(workdir / f'runtime-{vname}'), tag='higenm', gpu=0)
    config.use_amp, config.verbose = False, 0
    runner = HiGeN_Runner(config)
    for tag in ('train', 'dev', 'test'):
        ordered = sorted(zip(getattr(runner, f'file_names_{tag}'), getattr(runner, f'graphs_{tag}')))
        setattr(runner, f'file_names_{tag}', [x[0] for x in ordered])
        setattr(runner, f'graphs_{tag}', [x[1] for x in ordered])
    runner.stat_HG_pmf = PMF_stat_HG(runner.graphs_train)
    runner.stat_HG_pmf.compute_stat_of_degree(runner.graphs_train)
    config.model.stat_HG_pmf = runner.stat_HG_pmf
    config.model.max_num_nodes = [6, 201]
    model = Graph_Gen_MultiLevels(config).to(config.device)
    warm = HigenData(config, runner.file_names_train, len(runner.file_names_train), tag='materialize')
    with torch.no_grad():
        model.eval()
        model(warm.to_device(warm.collate_fn([warm[0], warm[1]]), config.device))
    if vname != 'released':
        patch_leaf_without_replacement(model, mode=vname)
    return config, runner, model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--piz', type=Path, default=Path('exp/ablation_backbone/piz-higenm'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/reports/ablation-backbone/higen-m-fix'))
    parser.add_argument('--data', type=Path, default=Path('data/paper_candidates'))
    parser.add_argument('--steps', type=int, nargs='+', default=[32000, 96000])
    parser.add_argument('--seeds', type=int, nargs='+', default=[1234, 2345, 3456])
    parser.add_argument('--per-seed', type=int, default=40)
    args = parser.parse_args()

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    arm_dir = args.piz / 'higen_m'
    args.output.mkdir(parents=True, exist_ok=True)
    summary_path = args.output / 'summary.json'
    results = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    references = None
    for vname in ('released', 'no_replace', 'no_replace_cap', 'topk'):
        config, runner, model = build_higen_m(arm_dir, args.data, args.output / 'work', vname)
        if references is None:
            references = {
                'test': MMDReference(graphs_from_files(runner.file_names_test)),
                'validation': MMDReference(graphs_from_files(runner.file_names_dev)),
            }
        for step in args.steps:
            key = f'higen_m@{step}:{vname}'
            if key in results:
                print('SKIP', key, flush=True)
                continue
            state = load_weights(model, arm_dir / f'step_{step:09d}.pth')
            assert state['optimizer_step'] == step, state
            started = time.monotonic()
            rows = []
            with isolated_evaluation(model):
                for seed in args.seeds:
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    roots = runner.stat_HG_pmf.sample2(args.per_seed)
                    generated, structures = [], []
                    for index, (levels, nodes, weight, edges) in enumerate(roots):
                        root = HG.make_root_graph(num_leafnodes=nodes, sum_leafedges=weight, num_leafedges=edges,
                                                  n_levels=levels, hg_name=f'hm-{step}-{vname}-{seed}-{index}').to(config.device)
                        hierarchy = model.generate([root])[0].to_networkx(level='all')
                        generated.append(hierarchy[-1])
                        structures.append(structure(hierarchy))
                    features = graph_features(generated)
                    row = {
                        'seed': seed,
                        'scores': {split: ref.compare(features)[0] for split, ref in references.items()},
                        'structure': {k: float(np.mean([s[k] for s in structures])) for k in structures[0]},
                    }
                    rows.append(row)
            test_means = {k: 1000.0 * float(np.mean([r['scores']['test'][k] for r in rows])) for k in rows[0]['scores']['test']}
            test_stds = {k: 1000.0 * float(np.std([r['scores']['test'][k] for r in rows], ddof=1)) for k in rows[0]['scores']['test']}
            val_means = {k: 1000.0 * float(np.mean([r['scores']['validation'][k] for r in rows])) for k in rows[0]['scores']['validation']}
            struct_means = {k: float(np.mean([r['structure'][k] for r in rows])) for k in rows[0]['structure']}
            results[key] = {
                'arm': 'higen_m',
                'step': step,
                'variant': vname,
                'seconds': round(time.monotonic() - started, 2),
                'test_mean_x1000': test_means,
                'test_std_x1000': test_stds,
                'val_mean_x1000': val_means,
                'structure_mean': struct_means,
                'rows': rows,
            }
            summary_path.write_text(json.dumps(results, indent=2))
            print(f'DONE {key} ({results[key]["seconds"]}s): '
                  f'Test Deg={test_means["mmd_degree"]:.2f} Clus={test_means["mmd_clustering"]:.2f} '
                  f'Orb={test_means["mmd_4orbits"]:.2f} Spec={test_means["mmd_spectral"]:.2f} | '
                  f'Nodes={struct_means["nodes"]:.1f} Edges={struct_means["edges"]:.1f} '
                  f'BudgetErr={struct_means["within_budget_error"]:.2f}', flush=True)


if __name__ == '__main__':
    main()
