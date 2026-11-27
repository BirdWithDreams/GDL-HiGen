"""Trace a few checkpoint generations without modifying model sampling behavior."""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from types import MethodType
from unittest.mock import patch
from contextlib import nullcontext

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import yaml
from higen_runner import HiGeN_Runner
from model_higen import Graph_Gen_MultiLevels
from utils.arg_helper import get_config
from utils.graph_helper import HG
from utils.train_helper import load_model
from scripts.audit_generation_budgets import compare_blocks


def scalar(value):
    return float(value.item() if hasattr(value, 'item') else value)


def trace_level(level, records, force_zero_edges=False):
    original = level.link_pred_part.get_loss_gen_part
    def wrapped(self, batch, parent_graph=None, to_gen=False, **kwargs):
        before = {int(g.part_id): {'budget': scalar(g.all_weight),
                  'remaining_before': scalar(g.remaining_weight),
                  'weight_before': scalar(torch.tril(torch.sparse_coo_tensor(
                      g.edge_index_orig, g.edge_weight_orig,
                      (g.num_nodes, g.num_nodes)).to_dense()).sum()),
                  'nodes': int(g.num_nodes)} for g in batch.to_data_list()}
        with (patch('torch.bernoulli', side_effect=lambda probs: torch.zeros_like(probs))
              if force_zero_edges and to_gen else nullcontext()):
            out = original(batch, parent_graph=parent_graph, to_gen=to_gen, **kwargs)
        for g in out:
            row = before[int(g.part_id)]
            row.update(part=int(g.part_id), completed=bool(g.is_completed),
                       weight_after=scalar(torch.tril(g.adj(is_weighted=True)).sum()))
            row['sampled_row_weight'] = row['weight_after'] - row['weight_before']
            for key in ('cutself_weight', 'cutset_weight', 'self_weight', 'remaining_weight'):
                if key in g and torch.isfinite(torch.as_tensor(g[key])).all():
                    row[key] = scalar(g[key])
            records.append(row)
        return out
    level.link_pred_part.get_loss_gen_part = MethodType(wrapped, level.link_pred_part)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', required=True, help='New output directory')
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--graphs', type=int, default=4)
    p.add_argument('--zero-root', action='store_true', help='Override sampled root edge budget with zero')
    p.add_argument('--leaf-cap', type=int, help='Artificial outer leaf node cap')
    p.add_argument('--zero-leaf-edges', action='store_true', help='Force leaf Bernoulli samples to zero')
    args = p.parse_args()
    if args.graphs < 1:
        p.error('--graphs must be positive')
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    cfg = yaml.safe_load(Path(args.config).read_text())
    if cfg['dataset']['is_overwrite_precompute']:
        p.error('Preprocessing overwrite must be disabled')
    if cfg['model']['dist'] != 'mix_multinomial+PartBern' or cfg['model']['gen_completion'] != 'NumEdges_None' or cfg['model']['is_connected_graph']:
        p.error('This trace interprets only false-connectivity mix_multinomial+PartBern with NumEdges_None')
    cfg['train']['is_resume'] = False
    cfg['test']['is_vis'] = False
    config_path = out / 'input.yaml'
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    config = get_config(str(config_path), exp_dir=str(out / 'run'), tag='trace', gpu=-1)
    config.use_amp = False
    runner = HiGeN_Runner(config)
    try:
        runner.stat_HG_pmf.compute_stat_of_degree(runner.graphs_train)
        model = Graph_Gen_MultiLevels(config).to(config.device)
        load_model(model, str(Path(args.checkpoint).resolve()), config.device)
        model.eval()
        if args.leaf_cap is not None:
            if args.leaf_cap < 1:
                p.error('--leaf-cap must be positive')
            model.graph_gen_levels[-1].max_num_nodes = args.leaf_cap
        traces = [[] for _ in model.graph_gen_levels]
        for index, (level, records) in enumerate(zip(model.graph_gen_levels, traces)):
            trace_level(level, records, args.zero_leaf_edges and index == len(traces) - 1)
        stats = runner.stat_HG_pmf.sample2(n_sample=args.graphs, leaf_edge_weight=1)
        graphs = []
        for i, (n_levels, nodes, edges, num_edges) in enumerate(stats):
            if args.zero_root:
                edges = torch.zeros_like(edges)
                num_edges = 0
            root = HG.make_root_graph(n_levels=n_levels, num_leafnodes=nodes, sum_leafedges=edges,
                                      num_leafedges=num_edges, hg_name=f'HG{i}').to(config.device)
            starts = [len(x) for x in traces]
            with torch.no_grad():
                hg = model.generate([root])[0]
            levels = []
            for index, level in enumerate(model.graph_gen_levels):
                steps = traces[index][starts[index]:]
                if not steps:
                    continue
                parent = root if index == 0 else hg[index - 1]
                parts = []
                for part_id, part in enumerate(parent.child_part):
                    rows = [x for x in steps if x['part'] == part_id]
                    parts.append({'part': part_id, 'final_nodes': int(part.num_nodes),
                                  'completed': bool(part.is_completed),
                                  'stop_observation': ('no sampled step' if not rows else
                                      'outer loop exhausted without completion' if not part.is_completed else
                                      'budget exceeded' if level.dist_part == 'mix_Bernouli' and
                                      rows[-1]['weight_after'] > rows[-1]['budget'] else
                                      'remaining budget exhausted' if level.dist_part == 'mix_multinomial' and
                                      rows[-1].get('remaining_weight', 1) <= 0 else 'other completion'),
                                  'steps': rows})
                levels.append({'level': index, 'distribution': level.dist_part,
                               'completion': level.link_pred_part.gen_completion_part,
                               'outer_node_cap': int(level.max_num_nodes), 'parts': parts})
            record = {'index': i, 'input_budget': scalar(edges), 'levels': levels}
            if hg[-2] is not None:
                parent, leaf = hg[-2], hg[-1]
                parent_adj, leaf_adj = parent.adj(is_weighted=True), leaf.adj(is_weighted=True)
                parts, biparts = compare_blocks(parent_adj, leaf_adj,
                                                 [part.num_nodes for part in parent.child_part])
                record.update(parent_total=scalar(torch.tril(parent_adj).sum()),
                              leaf_total=scalar(torch.tril(leaf_adj).sum()),
                              part_budgets=parts, bipart_budgets=biparts)
            graphs.append(record)
        digest = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        report = {'config': str(Path(args.config).resolve()), 'config_sha256': digest(args.config),
                  'checkpoint': str(Path(args.checkpoint).resolve()), 'checkpoint_sha256': digest(args.checkpoint),
                  'seed': args.seed, 'zero_root_override': args.zero_root,
                  'leaf_cap_override': args.leaf_cap, 'zero_leaf_edges_override': args.zero_leaf_edges,
                  'graphs': graphs}
        (out / 'trace.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    finally:
        runner.writer.close()


if __name__ == '__main__':
    main()
