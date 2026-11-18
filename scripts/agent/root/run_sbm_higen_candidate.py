"""Train one fresh SBM HiGen candidate and score its validation-selected checkpoint."""

import argparse
import hashlib
import json
import lzma
import math
import os
import pickle
import subprocess
import sys
from pathlib import Path
from statistics import mean

import yaml
from scipy.stats import rankdata

from utils.arg_helper import get_config
from utils.evaluate_metrics import evaluate
from utils.wandb_logging import track_run


METRICS = ('mmd_degree', 'mmd_clustering', 'mmd_4orbits', 'mmd_spectral')
SAMPLING_SEEDS = (1234, 2345, 3456)


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def verify(config_path, output):
    config = get_config(str(config_path), exp_dir=str(output / 'preflight'), tag='effective', gpu=0)
    expected = {
        'cuda': config.use_gpu,
        'SBM': config.dataset.name == 'SBM',
        'two-level Louvain': (config.dataset.num_levels, config.dataset.coarsening_alg) == (2, 'Louvain'),
        'BFSDC': config.model.node_order == config.dataset.node_order == 'BFSDC',
        'read-only split cache': config.dataset.holdout_validation and not config.dataset.is_overwrite_precompute,
        'Adam settings': (config.train.optimizer, config.train.lr, config.train.wd) == ('Adam', 0.0005, 0),
        'constant rate': not config.train.lr_decay_epoch,
        'full uninterrupted budget': not config.train.is_resume and config.train.max_epoch == 5000,
        'batch and checkpoints': (config.train.batch_size, config.train.snapshot_epoch) == (2, 250),
        'GraphGPS': (config.gt.layer_type, config.gt.layers, config.gt.dim_hidden) == ('CustomGatedGCN+BiasedTransformer', 8, 128),
        'community attention mask': config.model.mask_bipart_attention is True,
        'per-level parent models': config.model.context_parent == 'GPSModel_indv',
        'HiGen output': (config.model.dist, config.model.num_mix_component) == ('mix_multinomial+PartBern', 20),
        'SignNet': config.posenc_SignNet.eigen.max_freqs == 8 and config.posenc_SignNet.eigen.exclude_zero,
        'RWSE': config.posenc_RWSE.kernel.times_func == 'range(1,9)',
    }
    failed = [name for name, valid in expected.items() if not valid]
    if failed:
        raise ValueError(f'Unexpected effective configuration: {failed}')

    root = Path(config.dataset.data_path)
    inputs = [root / 'sbm_200.pt']
    ids = set()
    for split, count in [('train', 128), ('dev', 32), ('test', 40)]:
        files = sorted((root / 'SBM' / f'model_higen_{split}_BFSDC_precompute').glob('*.p'))
        if len(files) != count:
            raise ValueError(f'Expected {count} cached {split} graphs, found {len(files)}')
        for path in files:
            with path.open('rb') as file:
                hierarchy = pickle.load(file)[0]
            identity = hierarchy.leaf_graph().id
            if identity in ids:
                raise ValueError(f'Duplicate graph identity across the split caches: {identity}')
            ids.add(identity)
        inputs.extend(files)
    if ids != {f'sbm{index}' for index in range(200)}:
        raise ValueError('Cached splits do not cover all 200 raw SBM graph IDs')
    references = root / 'DEV_TEST' / 'SBM'
    inputs.extend(references / f'{split}_graphs_SBM.pickle' for split in ('DEV', 'TEST'))
    write_json(output / 'input-sha256.json', {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs})
    print('Effective configuration verified. Cached SBM split contains 128/32/40 disjoint graph IDs.', flush=True)
    return references


def sample_scores(config, output, split, epoch, reference):
    model_dir = Path(config['test']['test_model_dir'])
    if not (model_dir / f'model_snapshot_{epoch:07d}.pth').is_file():
        raise FileNotFoundError(f'Missing epoch {epoch} snapshot in {model_dir}')
    replicates = []
    for seed in SAMPLING_SEEDS:
        tag = f'{split}-{epoch:04d}-{seed}'
        sampling = {**config, 'seed': seed, 'test': {**config['test'], 'num_test_gen': len(reference)}}
        config_path = output / f'{tag}.yaml'
        config_path.write_text(yaml.safe_dump(sampling, sort_keys=False))
        subprocess.run([sys.executable, '-u', 'main.py', '-c', str(config_path), '-t', '--model_name', str(epoch),
                        '--tag', tag], check=True)
        generated = model_dir / f'-{tag}' / f'gen_graphs_epoch_{epoch:07d}.pickle.xz'
        with lzma.open(generated, 'rb') as file:
            leaf_graphs = [hierarchy[-1] for hierarchy in pickle.load(file)]
        if len(leaf_graphs) != len(reference) or any(graph is None or len(graph) == 0 for graph in leaf_graphs):
            raise ValueError(f'Wrong count or empty generated graph in {generated}')
        scores = {key: float(value) for key, value in evaluate(reference, leaf_graphs, METRICS).items()}
        if set(scores) != set(METRICS) or not all(math.isfinite(value) for value in scores.values()):
            raise ValueError(f'Invalid metric result for {tag}')
        replicates.append({'seed': seed, **scores})
    return {'epoch': epoch, 'mean': {key: mean(row[key] for row in replicates) for key in METRICS},
            'replicates': replicates}


def select_checkpoint(validation):
    ranks = [rankdata([row['mean'][metric] for row in validation]) for metric in METRICS]
    scores = zip(*(rank.tolist() for rank in ranks))
    return min(zip(scores, validation), key=lambda pair: (sum(pair[0]), pair[1]['epoch']))[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = yaml.safe_load(Path('configs/paper_candidate_SBM_higen.yaml').read_text())
    config['exp_dir'] = str(output / 'models')
    config['train'].update(batch_size=2, snapshot_epoch=250)
    config['test']['test_model_dir'] = str(output / 'models' / 'SBM' / '-')
    config_path = output / 'training.yaml'
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    references = verify(config_path, output)
    if args.preflight_only:
        return

    subprocess.run([sys.executable, '-u', 'main.py', '-c', str(config_path)], check=True,
                   env={**os.environ, 'WANDB_NAME': 'sbm-higen-fresh-training'})

    with (references / 'DEV_graphs_SBM.pickle').open('rb') as file:
        dev = pickle.load(file)
    validation = []
    os.environ['WANDB_NAME'] = 'sbm-higen-fresh-evaluation'
    with track_run('evaluation', output, {'dataset': 'SBM', 'sampling_seeds': SAMPLING_SEEDS}) as tracking:
        for epoch in range(250, 5001, 250):
            row = sample_scores(config, output, 'validation', epoch, dev)
            validation.append(row)
            write_json(output / 'validation.json', validation)
            print(f'Validation epoch {epoch}: {row["mean"]}', flush=True)
            if tracking is not None:
                tracking.log({'epoch': epoch, **{f'validation/{key}': value for key, value in row['mean'].items()}})

        selected = select_checkpoint(validation)
        write_json(output / 'selected-checkpoint.json', selected)
        print(f'Selected checkpoint {selected["epoch"]} using validation MMD ranks.', flush=True)
        with (references / 'TEST_graphs_SBM.pickle').open('rb') as file:
            test = pickle.load(file)
        result = sample_scores(config, output, 'test', selected['epoch'], test)
        write_json(output / 'test-result.json', result)
        print(f'Test epoch {selected["epoch"]}: {result["mean"]}', flush=True)
        if tracking is not None:
            tracking.log({'epoch': selected['epoch'], **{f'test/{key}': value for key, value in result['mean'].items()}})


if __name__ == '__main__':
    main()
