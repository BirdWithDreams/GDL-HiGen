"""Diagnostics for fixed SBM checkpoints; preserves training code and snapshots."""

import argparse
import hashlib
import inspect
import json
import lzma
import pickle
import textwrap
from pathlib import Path

import networkx as nx
import numpy as np
import torch

from higen_runner import HiGeN_Runner
from model_higen import Graph_Gen_MultiLevels
import model_higen
from utils.arg_helper import get_config
from utils.evaluate_metrics import evaluate
from utils.higen_data import HigenData
from utils.train_helper import load_model


RUN = Path('exp/sbm-higen-fresh-20261106')
METRICS = ('mmd_degree', 'mmd_clustering', 'mmd_4orbits', 'mmd_spectral')
SEEDS = (1234, 2345, 3456)


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def setup(output):
    config = get_config(str(RUN / 'training.yaml'), exp_dir=str(output / 'runtime'), tag='diagnostic', gpu=0)
    config.use_amp = False
    config.train.is_resume = False
    config.test.is_vis = False
    config.verbose = 0
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    runner = HiGeN_Runner(config)
    runner.stat_HG_pmf.compute_stat_of_degree(runner.graphs_train)
    return config, runner


def objective(config, runner, output, epochs):
    model = Graph_Gen_MultiLevels(config).to(config.device)
    rows = []
    for epoch in epochs:
        load_model(model, RUN / f'models/SBM/-/model_snapshot_{epoch:07d}.pth', config.device)
        model.eval()
        for split, files in [('train', runner.file_names_train), ('validation', runner.file_names_dev)]:
            dataset = HigenData(config, files, len(files), tag=split)
            loader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0,
                                                 collate_fn=dataset.collate_fn)
            batches = []
            components = [[] for _ in model.graph_gen_levels]
            original_methods = [level.forward for level in model.graph_gen_levels]
            # HiGen invokes level.forward directly, bypassing PyTorch forward hooks.
            for index, level in enumerate(model.graph_gen_levels):
                def capture(*inputs, index=index, original=original_methods[index], **kwargs):
                    result = original(*inputs, **kwargs)
                    components[index].append([float(value) for value in result])
                    return result
                level.forward = capture
            np.random.seed(1234)
            torch.manual_seed(1234)
            try:
                with torch.no_grad():
                    for batch in loader:
                        loss = model(dataset.to_device(batch, config.device))
                        if not torch.isfinite(loss):
                            raise ValueError('Non-finite diagnostic objective')
                        batches.append(float(loss))
            finally:
                for level, original in zip(model.graph_gen_levels, original_methods):
                    level.forward = original
            row = {'epoch': epoch, 'split': split, 'graphs': len(files),
                   'mean_normalized_objective': float(np.mean(batches)),
                   'levels_total_community_bipartite': [np.mean(values, axis=0).tolist() for values in components]}
            rows.append(row)
            save(output / 'objective.json', rows)
            print(row, flush=True)
    del model


def hierarchy_stats(hierarchy):
    coarse, leaf = hierarchy
    within, between, repeated = 0, 0, 0
    communities = {}
    for node, data in leaf.nodes(data=True):
        communities.setdefault(int(data['part_id_of_node']), []).append(node)
    budgets = []
    actual = []
    for part, nodes in communities.items():
        budgets.append(float(coarse.get_edge_data(part, part, {}).get('edge_weight', 0)))
        actual.append(leaf.subgraph(nodes).number_of_edges())
    for u, v, data in leaf.edges(data=True):
        if u == v:
            continue
        if leaf.nodes[u]['part_id_of_node'] == leaf.nodes[v]['part_id_of_node']:
            within += 1
        else:
            between += 1
        repeated += max(float(data.get('edge_weight', 1)) - 1, 0)
    within_capacity = sum(len(nodes) * (len(nodes) - 1) / 2 for nodes in communities.values())
    between_capacity = len(leaf) * (len(leaf) - 1) / 2 - within_capacity
    return {'nodes': len(leaf), 'edges': leaf.number_of_edges(),
            'degree': 2 * leaf.number_of_edges() / len(leaf),
            'clustering': nx.average_clustering(leaf), 'communities': len(communities),
            'within_density': within / max(within_capacity, 1),
            'between_density': between / max(between_capacity, 1),
            'within_budget': sum(budgets), 'within_edges': sum(actual),
            'within_budget_error': sum(actual) - sum(budgets),
            'max_part_budget_error': max([a-b for a, b in zip(actual, budgets)], default=0),
            'coarse_total_weight': sum(float(data.get('edge_weight', 1)) for _, _, data in coarse.edges(data=True)),
            'duplicate_edge_weight': repeated}


def summarize(hierarchies):
    rows = [hierarchy_stats(hierarchy) for hierarchy in hierarchies]
    return {'graphs': len(rows), **{key: float(np.mean([row[key] for row in rows])) for key in rows[0]}}


def structures(runner, output, epochs):
    results = []
    for split, graphs in [('train', runner.graphs_train), ('validation', runner.graphs_dev)]:
        hierarchies = [graph[0].to_networkx(level='all') for graph in graphs]
        results.append({'source': split, **summarize(hierarchies)})
    for epoch in epochs:
        for seed in SEEDS:
            path = RUN / f'models/SBM/-/-validation-{epoch:04d}-{seed}/gen_graphs_epoch_{epoch:07d}.pickle.xz'
            with lzma.open(path, 'rb') as file:
                hierarchies = pickle.load(file)
            results.append({'source': 'generated', 'epoch': epoch, 'seed': seed, **summarize(hierarchies)})
    save(output / 'structures.json', results)
    for row in results:
        print(row, flush=True)


def patch_sampling(policy, output, temperature):
    if policy == 'released':
        if temperature != 1:
            original = inspect.getsource(model_higen.Edge_Link_Prediction.get_loss_gen_part)
            target = '_prob_edges = torch.sigmoid(_log_theta[:, alpha])'
            if original.count(target) != 1 or temperature <= 0:
                raise ValueError('Unexpected Bernoulli sampler or invalid temperature')
            modified = original.replace(target, f'_prob_edges = torch.sigmoid(_log_theta[:, alpha] / {temperature})')
            namespace = {}
            exec(compile(textwrap.dedent(modified), '<diagnostic-leaf-temperature>', 'exec'), vars(model_higen), namespace)
            model_higen.Edge_Link_Prediction.get_loss_gen_part = namespace['get_loss_gen_part']
            save(output / 'sampling-policy.json', {'policy': policy, 'leaf_logit_temperature': temperature,
                 'original_sha256': hashlib.sha256(original.encode()).hexdigest(), 'training_code_modified': False})
        return
    # Diagnostic-only method replacements, scoped to this Python process.
    # The rest of each original method is left byte-for-byte unchanged.
    patched = []
    for method_name in ('get_loss_gen_part', 'get_loss_gen_bipart'):
        original = inspect.getsource(getattr(model_higen.Edge_Link_Prediction, method_name))
        modified = original.replace('alpha = _prob_alpha.argmax()',
                                    'alpha = torch.distributions.Categorical(probs=_prob_alpha).sample()')
        modified = modified.replace('alpha = prob_alpha.argmax()',
                                    'alpha = torch.distributions.Categorical(probs=prob_alpha).sample()')
        if modified == original or modified.count('Categorical(probs=') != 2:
            raise ValueError(f'Unexpected mixture sampler source in {method_name}')
        namespace = {}
        exec(compile(textwrap.dedent(modified), f'<diagnostic-{method_name}>', 'exec'), vars(model_higen), namespace)
        setattr(model_higen.Edge_Link_Prediction, method_name, namespace[method_name])
        patched.append({'method': method_name, 'original_sha256': hashlib.sha256(original.encode()).hexdigest()})
    if policy == 'ancestral':
        def binomial(total_count, probs, mode=True, n_sample=1):
            return torch.distributions.Binomial(total_count=total_count, probs=probs).sample()

        def multinomial(total_count, probs, mode=True, n_sample=1):
            count = int(total_count.item())
            if count == 0:
                return torch.zeros_like(probs)
            return torch.distributions.Multinomial(total_count=count, probs=probs).sample()

        model_higen.binomial_sampler = binomial
        model_higen.multinomial_sampler = multinomial
    save(output / 'sampling-policy.json', {'policy': policy, 'method_patches': patched,
         'ancestral_draws': policy == 'ancestral', 'training_code_modified': False})


def sampling(config, runner, output, epochs, policy, seeds, count, temperature):
    patch_sampling(policy, output, temperature)
    model = Graph_Gen_MultiLevels(config).to(config.device)
    with Path('data/paper_candidates/DEV_TEST/SBM/DEV_graphs_SBM.pickle').open('rb') as file:
        reference = pickle.load(file)
    rows = []
    for epoch in epochs:
        load_model(model, RUN / f'models/SBM/-/model_snapshot_{epoch:07d}.pth', config.device)
        model.eval()
        for seed in seeds:
            np.random.seed(seed)
            torch.manual_seed(seed)
            root_stats = runner.stat_HG_pmf.sample2(count)
            roots = [model_higen.HG.make_root_graph(num_leafnodes=n_node, sum_leafedges=n_weight,
                      num_leafedges=n_edge, n_levels=n_level, hg_name=f'diagnostic-{index}').to(config.device)
                      for index, (n_level, n_node, n_weight, n_edge) in enumerate(root_stats)]
            graphs = []
            with torch.no_grad():
                for root in roots:
                    graphs.extend(model.generate([root]))
            hierarchies = [graph.to_networkx(level='all', add_child_cluster=True) for graph in graphs]
            path = output / f'{policy}-{epoch}-{seed}.pickle.xz'
            with lzma.open(path, 'wb') as file:
                pickle.dump(hierarchies, file)
            scores = dict(evaluate(reference, [h[-1] for h in hierarchies], METRICS))
            row = {'policy': policy, 'leaf_temperature': temperature, 'epoch': epoch, 'seed': seed, 'metrics': scores,
                   'root_node_count': float(np.mean([int(stat[1]) for stat in root_stats])),
                   'root_edge_budget': float(np.mean([float(stat[2]) for stat in root_stats])),
                   'structure': summarize(hierarchies)}
            rows.append(row)
            save(output / 'sampling.json', rows)
            print(row, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['objective', 'structures', 'sampling'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, nargs='+', default=[250, 1000, 2000, 5000])
    parser.add_argument('--policy', choices=['released', 'categorical', 'ancestral'], default='released')
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--count', type=int, default=32)
    parser.add_argument('--temperature', type=float, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cfg, experiment = setup(args.output)
    try:
        if args.task == 'objective':
            objective(cfg, experiment, args.output, args.epochs)
        elif args.task == 'structures':
            structures(experiment, args.output, args.epochs)
        else:
            sampling(cfg, experiment, args.output, args.epochs, args.policy, args.seeds, args.count, args.temperature)
    finally:
        experiment.writer.close()
