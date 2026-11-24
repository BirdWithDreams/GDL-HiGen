"""Load backbone-ablation checkpoints locally, recompute per-graph NLL and draw generation samples.

Run from the repository root. Inputs are the Piz results downloaded to --piz (one folder per arm with
training.yaml and step_*.pth). The data is the local copy of the split (data/paper_candidates, whose
200 files are byte-identical to Piz data/scaling-v1/small).

For each (arm, step) it writes to --output/<arm>/step_<step>/:
  losses.json            per-graph NLL (and level components) on train, validation and test
  samples-<sampler>.pickle.xz  list of dicts: seed, index, root (levels, nodes, weight, edges), coarse, leaf
  fixed-<sampler>.pickle.xz    repeated samples for fixed training roots (conditional diversity)
The generation loop mirrors utils.sbm_monitor.SBMEvaluator.evaluate (roots from stat_HG_pmf.sample2).
"""
import argparse
import json
import lzma
from pathlib import Path
import pickle
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
import yaml

from higen_runner import HiGeN_Runner
from model_higen import Graph_Gen_MultiLevels
from utils.arg_helper import get_config
from utils.graph_helper import HG, PMF_stat_HG
from utils.higen_data import HigenData
from utils.sbm_monitor import SBMEvaluator, isolated_evaluation


def build(arm_dir, data, workdir, sampler):
    raw = yaml.safe_load((arm_dir / 'training.yaml').read_text())
    raw['dataset']['data_path'] = str(data)
    raw['model']['gen_sampler'] = sampler
    workdir.mkdir(parents=True, exist_ok=True)
    config_file = workdir / f'config-{sampler}.yaml'
    config_file.write_text(yaml.safe_dump(raw, sort_keys=False))
    config = get_config(str(config_file), exp_dir=str(workdir / 'runtime'), tag='analysis', gpu=0)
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
    return config, runner, model


def load_weights(model, path):
    with torch.serialization.safe_globals([torch.nn.parameter.UninitializedParameter,
                                          torch.nn.parameter.UninitializedBuffer]):
        payload = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict(payload['model'])
    return payload['training_state']


def generate(model, config, roots, seed, tag):
    out = []
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    for index, (levels, nodes, weight, edges) in enumerate(roots):
        root = HG.make_root_graph(num_leafnodes=nodes, sum_leafedges=weight, num_leafedges=edges,
                                  n_levels=levels, hg_name=f'{tag}-{seed}-{index}').to(config.device)
        coarse, leaf = model.generate([root])[0].to_networkx(level='all')
        out.append({'seed': seed, 'index': index, 'root': tuple(int(v) for v in (levels, nodes, weight, edges)),
                    'coarse': coarse, 'leaf': leaf})
    return out


def dump(path, value):
    with lzma.open(path, 'wb') as handle:
        pickle.dump(value, handle)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--piz', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=Path('data/paper_candidates'))
    parser.add_argument('--arm', required=True)
    parser.add_argument('--steps', type=int, nargs='+', required=True)
    parser.add_argument('--samplers', nargs='+', default=['released'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[11, 22, 33])
    parser.add_argument('--per-seed', type=int, default=64)
    parser.add_argument('--fixed-roots', type=int, default=8, help='training roots for conditional diversity')
    parser.add_argument('--fixed-repeats', type=int, default=8)
    parser.add_argument('--no-losses', action='store_true')
    parser.add_argument('--no-samples', action='store_true', help='only losses and fixed-root repeats')
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    arm_dir = args.piz / args.arm
    for sampler in args.samplers:
        config, runner, model = build(arm_dir, args.data, args.output / args.arm / 'work', sampler)
        stats = runner.stat_HG_pmf.graph_stat_list
        fixed_roots = [(s[3], s[0], s[1], s[2]) for s in
                       (stats[i] for i in np.random.default_rng(7).choice(len(stats), args.fixed_roots, replace=False))]
        for step in args.steps:
            folder = args.output / args.arm / f'step_{step:09d}'
            folder.mkdir(parents=True, exist_ok=True)
            state = load_weights(model, arm_dir / f'step_{step:09d}.pth')
            assert state['optimizer_step'] == step, state
            started = time.monotonic()
            with isolated_evaluation(model):
                if sampler == 'released' and not args.no_losses and not (folder / 'losses.json').exists():
                    evaluator = SBMEvaluator.__new__(SBMEvaluator)
                    evaluator.config, evaluator.bootstrap = config, 0
                    losses = {}
                    for split, files in (('train', runner.file_names_train), ('validation', runner.file_names_dev),
                                         ('test', runner.file_names_test)):
                        summary, records = evaluator.losses(model, files, split)
                        losses[split] = {'summary': summary, 'records': records}
                    (folder / 'losses.json').write_text(json.dumps(losses))
                    print('LOSSES', args.arm, step, {k: round(v['summary']['nll'], 4) for k, v in losses.items()}, flush=True)
                target = folder / f'samples-{sampler}.pickle.xz'
                if not args.no_samples and not target.exists():
                    samples = []
                    for seed in args.seeds:
                        random.seed(seed)
                        np.random.seed(seed)
                        torch.manual_seed(seed)
                        roots = runner.stat_HG_pmf.sample2(args.per_seed)
                        samples += generate(model, config, roots, seed, f'{args.arm}-{step}')
                    dump(target, samples)
                fixed_target = folder / f'fixed-{sampler}.pickle.xz'
                if args.fixed_roots and not fixed_target.exists():
                    fixed = []
                    for repeat in range(args.fixed_repeats):
                        for item in generate(model, config, fixed_roots, 1000 + repeat, f'fixed-{step}'):
                            item['root_index'], item['repeat'] = item['index'], repeat
                            fixed.append(item)
                    dump(fixed_target, fixed)
            print('DONE', args.arm, step, sampler, f'{time.monotonic() - started:.0f}s', flush=True)


if __name__ == '__main__':
    main()
