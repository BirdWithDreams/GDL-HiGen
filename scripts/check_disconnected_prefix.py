"""Exercise disconnected-prefix training and generation without changing a baseline."""
import argparse
import json
import pickle
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
# Match the existing checkpoint evaluator for the legacy MMD implementation.
np.float = float
import torch
import yaml

from higen_runner import HiGeN_Runner
from model_higen import Graph_Gen_MultiLevels
from utils.arg_helper import get_config
from utils.graph_helper import Data2, HG
from utils.higen_data import HigenData, get_augmented_graph
from utils.within_community import permute_within_communities
from evaluation_audit import score_graphs


def check_synthetic(config):
    # A-C-B is connected, but B has no edge to its predecessor A.
    adj = torch.tensor([[0., 0., 1.], [0., 0., 1.], [1., 1., 0.]])
    parent = Data2(num_nodes=1, edge_index=torch.tensor([[0], [0]]),
                   edge_weight=torch.tensor([2.]), id='synthetic', graph_name='synthetic')
    samples = {}
    for flag in (True, False):
        config.model.is_connected_graph = flag
        sample = get_augmented_graph(adj.clone(), parent, 0, 1, 0, 0, 1, True,
                                     config.model.edge_feat_dim, 4, torch.tensor(2),
                                     torch.tensor(2), config)
        samples[str(flag)] = {'cutset': sample.cutset_weight.item(),
                              'adjusted_target': sample.cutself_weight.item()}
    assert samples['True'] == {'cutset': 0, 'adjusted_target': -1}
    assert samples['False'] == {'cutset': 0, 'adjusted_target': 0}
    config.model.is_connected_graph = False
    return samples


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='configs/higen_Enz_paper.yaml')
    p.add_argument('--output', required=True, help='New directory for diagnostic artifacts')
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--graphs', type=int, default=12, help='Number of generated graphs')
    p.add_argument('--training-graphs', type=int, default=4, help='Number of reordered training graphs')
    p.add_argument('--steps', type=int, default=16, help='Number of optimizer steps')
    args = p.parse_args()
    if args.graphs < 1 or args.training_graphs < 2 or args.steps < args.training_graphs:
        p.error('Require positive --graphs, at least two --training-graphs, and --steps >= --training-graphs')
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    config_yaml = yaml.safe_load(Path(args.config).read_text())
    if config_yaml['dataset']['is_overwrite_precompute']:
        p.error('Use an existing cache; preprocessing overwrite must be false')
    config_yaml['model']['is_connected_graph'] = False
    config_yaml['train']['is_resume'] = False
    config_yaml['test']['is_vis'] = False
    config_yaml['seed'] = args.seed
    config_path = output / 'input.yaml'
    config_path.write_text(yaml.safe_dump(config_yaml, sort_keys=False))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    config = get_config(str(config_path), exp_dir=str(output / 'run'), tag='diagnostic', gpu=-1)
    config.use_amp = False
    config.train.num_workers = 0
    config.dataset.num_subgraph_batch = 100000
    report = {'training_seed': args.seed, 'synthetic': check_synthetic(config), 'status': 'running'}
    report_path = output / 'report.json'
    def save():
        report_path.write_text(json.dumps(report, indent=2) + '\n')
    save()
    runner = None
    try:
        runner = HiGeN_Runner(config)
        # Find a real cached graph whose permuted community has a zero-prefix node.
        selected = None
        for file in runner.file_names_train:
            with open(file, 'rb') as f:
                old = pickle.load(f)[0]
            if old.n_levels != 2:
                continue
            for perm_seed in range(32):
                graph, mapping = permute_within_communities(old, perm_seed)
                for part in graph[-1].part_ls:
                    adj = part.adj(is_weighted=True)
                    for index in range(1, part.num_nodes):
                        if not bool(torch.any(adj[index, :index])):
                            selected = (graph, perm_seed, int(part.part_id), index, mapping.tolist())
                            break
                    if selected:
                        break
                if selected:
                    break
            if selected:
                break
        if not selected:
            raise RuntimeError('Could not find a zero-prefix example in the training cache')
        graph, perm_seed, part_id, index, mapping = selected
        indices = torch.tensor(mapping, dtype=torch.long)
        if not torch.equal(old[-1].adj(is_weighted=True), graph[-1].adj(is_weighted=True)[indices][:, indices]):
            raise AssertionError('Permutation changed the weighted graph')
        example = output / 'example.p'
        with example.open('wb') as f:
            pickle.dump([graph], f)
        dataset = HigenData(config, file_names=[str(example)], num_graphs=1, tag='train')
        item = dataset[0]
        matches = [s for s in item[1][0] if int(s.part_id) == part_id and int(s.num_nodes) == index + 1]
        if len(matches) != 1 or float(matches[0].cutset_weight) != 0:
            raise AssertionError('Zero-prefix case was not retained by the data loader')
        config.model.is_connected_graph = True
        connected_dataset = HigenData(config, file_names=[str(example)], num_graphs=1, tag='train')
        connected_item = connected_dataset[0]
        if any(int(s.part_id) == part_id and int(s.num_nodes) == index + 1 for s in connected_item[1][0]):
            raise AssertionError('Connected-prefix setting unexpectedly retained the zero-prefix case')
        connected_keys = {(int(s.part_id), int(s.num_nodes)) for s in connected_item[1][0]}
        disabled_keys = {(int(s.part_id), int(s.num_nodes)) for s in item[1][0]}
        if not connected_keys or not connected_keys.issubset(disabled_keys):
            raise AssertionError('Connected-prefix cases are missing with the setting disabled')
        config.model.is_connected_graph = False
        if not item[0][0] or not item[1][0] or not item[1][1]:
            raise AssertionError('Example did not exercise both levels and the bipartite path')
        report['example'] = {'graph_id': str(graph[-1].id), 'permutation_seed': perm_seed,
                             'community': part_id, 'node_index': index, 'old_to_new': mapping,
                             'part_counts': [len(level[0]) for level in item],
                             'bipartite_counts': [len(level[1]) for level in item]}
        training_files = [str(example)]
        training_ids = [str(graph[-1].id)]
        for file in runner.file_names_train:
            if len(training_files) >= args.training_graphs:
                break
            with open(file, 'rb') as f:
                candidate = pickle.load(f)[0]
            if candidate.n_levels != 2 or str(candidate[-1].id) in training_ids:
                continue
            reordered, old_to_new = permute_within_communities(candidate, args.seed)
            if not torch.equal(candidate[-1].adj(is_weighted=True),
                               reordered[-1].adj(is_weighted=True)[old_to_new][:, old_to_new]):
                raise AssertionError('Permutation changed a training graph')
            path = output / f'training_graph_{len(training_files)}.p'
            with path.open('wb') as f:
                pickle.dump([reordered], f)
            training_files.append(str(path))
            training_ids.append(str(candidate[-1].id))
        if len(training_files) != args.training_graphs:
            raise RuntimeError('Insufficient distinct two-level training graphs')
        dataset = HigenData(config, file_names=training_files, num_graphs=len(training_files), tag='train')
        report['training'] = {'graph_ids': training_ids, 'first_graph_permutation_seed': perm_seed,
                              'other_graphs_permutation_seed': args.seed, 'steps_requested': args.steps,
                              'losses': [], 'parameters_with_gradients': []}
        save()
        model = Graph_Gen_MultiLevels(config).to('cpu')
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=config.train.lr, weight_decay=config.train.wd)
        for step in range(args.steps):
            item = dataset[step % len(training_files)]
            batch = dataset.to_device(dataset.collate_fn([item]), device='cpu')
            optimizer.zero_grad()
            loss = model(batch)
            if not bool(torch.isfinite(loss).all()):
                raise AssertionError(f'Non-finite loss at step {step + 1}')
            loss.backward()
            gradients = [p.grad for p in model.parameters() if p.grad is not None]
            if not gradients or not all(bool(torch.isfinite(g).all()) for g in gradients):
                raise AssertionError(f'Missing or non-finite gradients at step {step + 1}')
            optimizer.step()
            report['training']['losses'].append(float(loss.detach()))
            report['training']['parameters_with_gradients'].append(len(gradients))
            save()
            print(f'Step {step + 1}/{args.steps}: loss {loss.item():.6f}', flush=True)
        checkpoint = output / 'diagnostic_checkpoint.pth'
        torch.save(model.state_dict(), checkpoint)
        restored = Graph_Gen_MultiLevels(config).to('cpu')
        with torch.serialization.safe_globals([torch.nn.parameter.UninitializedParameter,
                                                torch.nn.parameter.UninitializedBuffer]):
            restored.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        restored.eval()
        generated = []
        start = time.monotonic()
        stats = runner.stat_HG_pmf.sample2(n_sample=args.graphs, leaf_edge_weight=1)
        with torch.no_grad():
            for i, (levels, nodes, edges, num_edges) in enumerate(stats):
                root = HG.make_root_graph(n_levels=levels, num_leafnodes=nodes,
                                          sum_leafedges=edges, num_leafedges=num_edges, hg_name=f'check{i}')
                generated.extend(restored.generate([root]))
        if len(generated) != args.graphs:
            raise AssertionError('Generated graph count differs from request')
        for hg in generated:
            if hg[-1] is None or hg[-1].num_nodes == 0:
                raise AssertionError('Generated an empty graph')
            for level in hg:
                if level is not None and (not bool(torch.isfinite(level.edge_weight).all()) or bool((level.edge_weight < 0).any())):
                    raise AssertionError('Invalid generated edge weights')
        with (output / 'generated.pickle').open('wb') as f:
            pickle.dump(generated, f)
        report['generation'] = {'count': len(generated), 'seconds': time.monotonic() - start,
                                'leaf_nodes': [g[-1].num_nodes for g in generated]}
        reference_graphs = [g[0].to_networkx(level='leaf', add_node_parts=True, add_child_cluster=True)
                            for g in runner.graphs_dev[:min(8, len(runner.graphs_dev))]]
        generated_graphs = [g.to_networkx(level='leaf', add_node_parts=False, add_child_cluster=True)
                            for g in generated]
        scores, orbit = score_graphs(reference_graphs, generated_graphs)
        if orbit['failed'] or not all(np.isfinite(value) for value in scores.values()):
            raise AssertionError('Non-finite metrics or orbit failures')
        report['metrics'] = {'scores': scores, 'orbit': orbit,
                             'note': 'Tiny diagnostic only; not an experiment or meaningful quality estimate.'}
        report['status'] = 'passed'
        save()
        print(f'Diagnostic passed; report: {report_path}')
    except Exception as exc:
        report['status'] = 'failed'
        report['error'] = repr(exc)
        save()
        raise
    finally:
        if runner is not None:
            runner.writer.close()


if __name__ == '__main__':
    main()
