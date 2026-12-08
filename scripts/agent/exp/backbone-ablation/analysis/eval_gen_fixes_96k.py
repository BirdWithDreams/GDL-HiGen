"""Evaluate generation-time paper-fidelity fixes on trained 60.8k and 96k GraphGPS checkpoints.

Compares:
  - released: gen_sampler='released', leaf_stop_inclusive=False, fix_gen_prefix_block=False
  - stop:     gen_sampler='released', leaf_stop_inclusive=True,  fix_gen_prefix_block=False
  - block:    gen_sampler='released', leaf_stop_inclusive=False, fix_gen_prefix_block=True
  - ancestral:gen_sampler='ancestral',leaf_stop_inclusive=False, fix_gen_prefix_block=False
  - all_fixes:gen_sampler='ancestral',leaf_stop_inclusive=True,  fix_gen_prefix_block=True
  - stop_block:gen_sampler='released',leaf_stop_inclusive=True,  fix_gen_prefix_block=True

Uses the exact 3 evaluator sampling seeds (1234, 2345, 3456) x 40 graphs per seed, scored against
the 40 test and 32 validation graphs of the disjoint 128/32/40 split.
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
import yaml

from higen_runner import HiGeN_Runner
from model_higen import Graph_Gen_MultiLevels
from utils.arg_helper import get_config
from utils.graph_helper import HG, PMF_stat_HG
from utils.higen_data import HigenData
from utils.sbm_monitor import MMDReference, graph_features, graphs_from_files, isolated_evaluation, structure
from generate_local import load_weights

VARIANTS = {
    'released':   {'gen_sampler': 'released',  'leaf_stop_inclusive': False, 'fix_gen_prefix_block': False},
    'stop':       {'gen_sampler': 'released',  'leaf_stop_inclusive': True,  'fix_gen_prefix_block': False},
    'stop_block': {'gen_sampler': 'released',  'leaf_stop_inclusive': True,  'fix_gen_prefix_block': True},
    'all_fixes':  {'gen_sampler': 'ancestral', 'leaf_stop_inclusive': True,  'fix_gen_prefix_block': True},
}


def build_variant(arm_dir, data, workdir, vname, flags):
    raw = yaml.safe_load((arm_dir / 'training.yaml').read_text())
    raw['dataset']['data_path'] = str(data)
    for k, v in flags.items():
        raw['model'][k] = v
    workdir.mkdir(parents=True, exist_ok=True)
    config_file = workdir / f'config-{vname}.yaml'
    config_file.write_text(yaml.safe_dump(raw, sort_keys=False))
    config = get_config(str(config_file), exp_dir=str(workdir / f'runtime-{vname}'), tag='genfix', gpu=0)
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--piz', type=Path, default=Path('exp/ablation_backbone/analysis-20261122/piz'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/reports/ablation-backbone/gen-fixes-96k'))
    parser.add_argument('--data', type=Path, default=Path('data/paper_candidates'))
    parser.add_argument('--arm', default='graphgps')
    parser.add_argument('--steps', type=int, nargs='+', default=[60800, 96000])
    parser.add_argument('--seeds', type=int, nargs='+', default=[1234, 2345, 3456])
    parser.add_argument('--per-seed', type=int, default=40)
    args = parser.parse_args()

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    arm_dir = args.piz / args.arm
    args.output.mkdir(parents=True, exist_ok=True)
    summary_path = args.output / 'summary.json'
    results = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    references = None
    for vname, flags in VARIANTS.items():
        config, runner, model = build_variant(arm_dir, args.data, args.output / 'work', vname, flags)
        if references is None:
            references = {
                'test': MMDReference(graphs_from_files(runner.file_names_test)),
                'validation': MMDReference(graphs_from_files(runner.file_names_dev)),
            }
        for step in args.steps:
            key = f'{args.arm}@{step}:{vname}'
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
                                                  n_levels=levels, hg_name=f'gf-{step}-{vname}-{seed}-{index}').to(config.device)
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
                'arm': args.arm,
                'step': step,
                'variant': vname,
                'flags': flags,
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
