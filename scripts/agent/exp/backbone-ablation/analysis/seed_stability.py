"""Generation-seed stability of the evaluation MMDs on fixed checkpoints (local, no training, no W&B).

Run from the repository root:
  python scripts/agent/exp/backbone-ablation/analysis/seed_stability.py --piz exp/ablation_backbone/analysis-20261122/piz \
      --output exp/ablation_backbone/seed-stability-20261124 --arm graphgps --steps 60800 96000
For each checkpoint and each of N sampling seeds it repeats exactly what the training-time evaluator does
(utils.sbm_monitor.SBMEvaluator.evaluate): seed python/numpy/torch, draw 40 roots with stat_HG_pmf.sample2,
generate one graph per root, compute TV-kernel biased MMD against the 40 test and 32 validation graphs.
The first three seeds are the evaluator's (1234, 2345, 3456), so the server values can be checked.
Also writes a real-vs-real reference: random 40-graph subsets of the training graphs against test.
Outputs per checkpoint: <output>/<arm>/step_<step>.json with per-seed scores and structure statistics.
"""
import argparse
import json
from pathlib import Path
import random
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import numpy as np
import torch

from generate_local import build, load_weights  # noqa: E402
from utils.graph_helper import HG  # noqa: E402
from utils.sbm_monitor import MMDReference, graph_features, graphs_from_files, isolated_evaluation, structure  # noqa: E402

DEFAULT_SEEDS = [1234, 2345, 3456] + [10_000 + 97 * i for i in range(17)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--piz', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=Path('data/paper_candidates'))
    parser.add_argument('--arm', required=True)
    parser.add_argument('--steps', type=int, nargs='+', required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=DEFAULT_SEEDS)
    parser.add_argument('--per-seed', type=int, default=40)
    parser.add_argument('--real-subsets', type=int, default=200)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    config, runner, model = build(args.piz / args.arm, args.data, args.output / args.arm / 'work', 'released')
    references = {'test': MMDReference(graphs_from_files(runner.file_names_test)),
                  'validation': MMDReference(graphs_from_files(runner.file_names_dev))}
    floor_path = args.output / 'real_vs_real.json'
    if not floor_path.exists():
        train = graphs_from_files(runner.file_names_train)
        features = graph_features(train)
        rng = np.random.default_rng(2026)
        rows = []
        for _ in range(args.real_subsets):
            pick = rng.choice(len(train), args.per_seed, replace=False)
            rows.append(references['test'].compare({k: v[pick] for k, v in features.items()})[0])
        floor_path.parent.mkdir(parents=True, exist_ok=True)
        floor_path.write_text(json.dumps({'subsets': args.real_subsets, 'size': args.per_seed, 'reference': 'test',
                                          'scores': rows}, indent=1))
        print('FLOOR', {k: round(1000 * float(np.mean([r[k] for r in rows])), 2) for k in rows[0]}, flush=True)
    for step in args.steps:
        target = args.output / args.arm / f'step_{step:09d}.json'
        if target.exists():
            continue
        state = load_weights(model, args.piz / args.arm / f'step_{step:09d}.pth')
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
                                              n_levels=levels, hg_name=f'stab-{step}-{seed}-{index}').to(config.device)
                    hierarchy = model.generate([root])[0].to_networkx(level='all')
                    generated.append(hierarchy[-1])
                    structures.append(structure(hierarchy))
                features = graph_features(generated)
                row = {'seed': seed, 'scores': {split: ref.compare(features)[0] for split, ref in references.items()},
                       'structure': {k: float(np.mean([s[k] for s in structures])) for k in structures[0]}}
                rows.append(row)
                print('SEED', args.arm, step, seed, {k: round(1000 * v, 2) for k, v in row['scores']['test'].items()},
                      flush=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({'arm': args.arm, 'step': step, 'per_seed': args.per_seed,
                                      'seconds': time.monotonic() - started, 'rows': rows}, indent=1))
        print('DONE', args.arm, step, f'{time.monotonic() - started:.0f}s', flush=True)


if __name__ == '__main__':
    main()
