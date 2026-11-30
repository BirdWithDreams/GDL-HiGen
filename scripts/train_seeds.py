"""Run independent training jobs from one configuration without overwriting runs."""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml
from run_record import snapshot, finish

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/higen_Enz_paper.yaml')
    parser.add_argument('--seeds', default='1234,1235,1236')
    parser.add_argument('--output', required=True, help='Directory for this group of runs')
    parser.add_argument('--gpu', type=int, default=-1, help='Device selector; -1 uses CPU')
    parser.add_argument('--permutation-seed', type=int, help='Fixed cache permutation seed, when applicable')
    parser.add_argument('--augmentation-seeds', help='One independent augmentation seed per training seed, in the same order')
    parser.add_argument('--prepare-only', action='store_true', help='Write configurations without training')
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(',')]
    if not seeds or len(set(seeds)) != len(seeds) or any(s < 0 or s >= 2**32 for s in seeds):
        parser.error('Seeds must be distinct integers between 0 and 2^32-1')
    augmentation_seeds = None
    if args.augmentation_seeds is not None:
        try:
            augmentation_seeds = [int(s) for s in args.augmentation_seeds.split(',')]
        except ValueError:
            parser.error('Augmentation seeds must be integers')
        if (len(augmentation_seeds) != len(seeds) or len(set(augmentation_seeds)) != len(seeds)
                or any(s < 0 or s >= 2**32 for s in augmentation_seeds)
                or set(augmentation_seeds) & set(seeds)):
            parser.error('Use one distinct, valid augmentation seed per training seed, disjoint from training seeds')
        if args.permutation_seed is not None:
            parser.error('Use an unpermuted cache for the augmentation study')
    config_path = Path(args.config).resolve()
    config = yaml.safe_load(config_path.read_text())
    if config['dataset'].get('within_community_augmentation_seed') is not None:
        parser.error('Set augmentation seeds through --augmentation-seeds, not the base config')
    if config['train'].get('is_resume'):
        parser.error('Base configuration must disable training resume')
    if config['dataset'].get('is_overwrite_precompute'):
        parser.error('Preprocessing overwrite must be disabled to preserve the shared split')
    output = Path(args.output).resolve()
    if output == ROOT or output in ROOT.parents or output == config_path.parent or output in config_path.parents:
        parser.error('Output must not contain the project or input configuration')
    if output.exists():
        parser.error(f'Output already exists; choose a new directory: {output}')
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for index, seed in enumerate(seeds):
        run_dir = output / f'seed_{seed}'
        run_dir.mkdir()
        run_config = copy.deepcopy(config)
        run_config['seed'] = seed
        augmentation_seed = augmentation_seeds[index] if augmentation_seeds is not None else None
        if augmentation_seed is not None:
            run_config['dataset']['within_community_augmentation_seed'] = augmentation_seed
        run_config['exp_dir'] = str(run_dir / 'checkpoints')
        config_file = run_dir / 'input.yaml'
        config_file.write_text(yaml.safe_dump(run_config, sort_keys=False))
        command = [sys.executable, str(ROOT / 'main.py'), '-c', str(config_file), '--gpu', str(args.gpu), '--tag', f'seed_{seed}']
        cache = Path(config['dataset']['data_path']) / config['dataset']['name']
        if not cache.is_absolute():
            cache = ROOT / cache
        split_manifest = json.loads((cache / 'split_manifest.json').read_text())
        snapshot(run_dir / 'provenance', config_file, cache, command,
                 {'training': seed, 'split': split_manifest.get('seed'),
                  'permutation': args.permutation_seed, 'augmentation': augmentation_seed, 'generation': None}, args.gpu)
        records.append({'seed': seed, 'augmentation_seed': augmentation_seed, 'config': str(config_file), 'command': command,
                        'model_dir': str(run_dir / 'checkpoints' / config['dataset']['name'] / f'-seed_{seed}'),
                        'status': 'prepared'})
    manifest = output / 'runs.json'
    def save():
        manifest.write_text(json.dumps({'base_config': str(config_path), 'runs': records}, indent=2) + '\n')
    save()
    if args.prepare_only:
        print(f'Prepared {len(records)} runs in {output}')
        return
    for record in records:
        record['status'] = 'running'
        save()
        run_dir = output / f"seed_{record['seed']}"
        loaded_order = run_dir / 'loaded_graph_order.json'
        runtime_config = run_dir / 'runtime_config.yaml'
        # When called by a study coordinator, keep its advisory lock alive in
        # the actual training process even if the launcher is terminated.
        lock_fd = os.environ.get('HIGEN_STUDY_LOCK_FD')
        inherited_fds = (int(lock_fd),) if lock_fd is not None else ()
        with open(run_dir / 'training.log', 'w') as log:
            result = subprocess.run(record['command'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                    pass_fds=inherited_fds,
                                    env={**os.environ, 'HIGEN_LOADED_GRAPH_ORDER': str(loaded_order),
                                         'HIGEN_RUNTIME_CONFIG': str(runtime_config)})
        finish(run_dir / 'provenance', record['model_dir'], loaded_order, result.returncode, runtime_config)
        record['returncode'] = result.returncode
        record['status'] = 'completed' if result.returncode == 0 else 'failed'
        save()
        if result.returncode:
            raise SystemExit(f"Training seed {record['seed']} failed; see its training.log")
        print(f"Completed seed {record['seed']}", flush=True)


if __name__ == '__main__':
    main()
