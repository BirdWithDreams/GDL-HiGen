"""Prepare and sequentially train matched BFSDC and within-community pilots."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/higen_Enz_paper.yaml')
    parser.add_argument('--output', required=True, help='New directory for the pilot and its cache')
    parser.add_argument('--epochs', type=int, default=50, help='Epochs per run (default: 50)')
    parser.add_argument('--training-seed', type=int, default=1234)
    parser.add_argument('--permutation-seed', type=int, default=5678)
    parser.add_argument('--gpu', type=int, default=-1, help='Device selector; -1 uses CPU')
    args = parser.parse_args()
    if args.epochs < 1 or not (0 <= args.training_seed < 2**32) or not (0 <= args.permutation_seed < 2**32):
        parser.error('Epochs must be positive and seeds must be between 0 and 2^32-1')
    config_path = Path(args.config).resolve()
    config = yaml.safe_load(config_path.read_text())
    if config['dataset']['name'] != 'enzyme' or config['dataset']['node_order'] != 'BFSDC' or config['model']['node_order'] != 'BFSDC':
        parser.error('Expected the ENZYMES BFSDC configuration')
    if config['dataset']['is_overwrite_precompute'] or config['train']['is_resume']:
        parser.error('Disable cache overwrite and training resume in the base configuration')
    source = (ROOT / config['dataset']['data_path'] / config['dataset']['name']).resolve()
    if not (source / 'split_manifest.json').is_file():
        parser.error(f'Missing split manifest: {source}')
    for split in ('train', 'dev', 'test'):
        folder = source / f'model_higen_{split}_BFSDC_precompute'
        if not folder.is_dir() or not any(folder.glob('*.p')):
            parser.error(f'Missing or empty cache: {folder}')
    output = Path(args.output).resolve()
    if output == source or source in output.parents:
        parser.error('Output must be outside the source dataset')
    output.mkdir(parents=True, exist_ok=False)
    cache = output / 'within_community_cache'
    common = copy.deepcopy(config)
    common['seed'] = args.training_seed
    common['model']['is_connected_graph'] = False
    common['train']['max_epoch'] = args.epochs
    # The training loop saves at fixed intervals. The greatest common divisor
    # ensures a final checkpoint and, for 1000 epochs, checkpoints every 200.
    common['train']['snapshot_epoch'] = math.gcd(args.epochs, 200)
    common['dataset']['data_path'] = str(source.parent) + os.sep
    common['exp_dir'] = str(output / 'checkpoints')
    baseline_config = output / 'bfsdc.yaml'
    baseline_config.write_text(yaml.safe_dump(common, sort_keys=False))
    cache_command = [sys.executable, str(ROOT / 'scripts/prepare_within_community.py'),
                     '--source', str(source), '--output', str(cache), '--seed', str(args.permutation_seed),
                     '--config', str(baseline_config)]
    manifest = {'training_seed': args.training_seed, 'permutation_seed': args.permutation_seed,
                'epochs': args.epochs, 'snapshot_epoch': common['train']['snapshot_epoch'],
                'base_config': str(config_path), 'source_dataset': str(source),
                'cache_command': cache_command, 'cache_status': 'pending', 'runs': []}
    manifest_path = output / 'runs.json'
    def save():
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    def execute(command, log_path):
        print(f'Running: {log_path.name}', flush=True)
        with log_path.open('w') as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, bufsize=1,
                                       env={**os.environ, 'PYTHONUNBUFFERED': '1'})
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end='', flush=True)
            return process.wait()
    save()
    manifest['cache_status'] = 'running'
    save()
    rc = execute(cache_command, output / 'cache_preparation.log')
    manifest['cache_status'] = 'completed' if rc == 0 else 'failed'
    manifest['cache_returncode'] = rc
    save()
    if rc:
        raise SystemExit('Cache preparation failed; see cache_preparation.log')
    reordered = copy.deepcopy(common)
    reordered['dataset']['data_path'] = str(cache) + os.sep
    reordered_config = output / 'within_community.yaml'
    reordered_config.write_text(yaml.safe_dump(reordered, sort_keys=False))
    for name, cfg_path in [('bfsdc', baseline_config), ('within_community', reordered_config)]:
        command = [sys.executable, str(ROOT / 'main.py'), '-c', str(cfg_path),
                   '--gpu', str(args.gpu), '--tag', name]
        manifest['runs'].append({'ordering': name, 'config': str(cfg_path), 'command': command,
                                 'model_dir': str(output / 'checkpoints' / 'enzyme' / f'-{name}'),
                                 'status': 'prepared'})
    save()
    for run in manifest['runs']:
        run['status'] = 'running'
        save()
        try:
            rc = execute(run['command'], output / f"{run['ordering']}.log")
        except KeyboardInterrupt:
            run['status'] = 'interrupted'
            save()
            raise
        run['returncode'] = rc
        run['status'] = 'completed' if rc == 0 else 'failed'
        save()
        if rc:
            raise SystemExit(f"{run['ordering']} training failed; see its log")
        print(f"Completed {run['ordering']}", flush=True)
    print(f'Pilot complete. Run details: {manifest_path}', flush=True)


if __name__ == '__main__':
    main()
