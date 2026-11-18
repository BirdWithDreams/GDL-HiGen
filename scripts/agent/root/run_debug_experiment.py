"""Run an isolated 200-epoch candidate and evaluate its 50-epoch snapshots."""
import argparse
from pathlib import Path
import subprocess
import sys
import yaml

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('config', help='Path to a configs/debug_paper_*.yaml configuration')
args = parser.parse_args()
path = Path(args.config)
if not path.name.startswith('debug_paper_'):
    raise SystemExit('Use a debug_paper_ configuration')
config = yaml.safe_load(path.read_text())
dataset = config['dataset']['name']
order = config['dataset']['node_order']
data_root = Path(config['dataset']['data_path'])
for split in ('train', 'dev', 'test'):
    folder = data_root / dataset / f'model_higen_{split}_{order}_precompute'
    if not folder.is_dir() or not list(folder.glob('*.p')):
        raise SystemExit(f'Missing {split} split: {folder}; see PAPER_CONFIGURATION_AUDIT.md')
run_dir = Path(config['test']['test_model_dir'])
if run_dir.exists():
    raise SystemExit(f'Refusing to overwrite existing experiment: {run_dir}')
if config['train']['max_epoch'] != 200 or config['train']['snapshot_epoch'] != 50:
    raise SystemExit('Expected a 200-epoch configuration with 50-epoch snapshots')

def run(*command):
    print('Running:', ' '.join(command), flush=True)
    subprocess.run([sys.executable, *command], cwd=root, check=True)

reference_dir = data_root / 'DEV_TEST' / dataset
for prefix in ('DEV_graphs', 'TEST_graphs'):
    if not (reference_dir / f'{prefix}_{dataset}.pickle').is_file():
        raise SystemExit(f'Missing reference export in {reference_dir}; export references before launching')
control = root / 'exp/debug-control' / dataset / Path(config['exp_dir']).name
control.mkdir(parents=True, exist_ok=False)
for epoch in (50, 100, 150, 200):
    if epoch == 50:
        segment = config
    else:
        with (run_dir / 'config.yaml').open() as f:
            segment = yaml.safe_load(f)
        if segment['train']['resume_epoch'] != epoch - 50:
            raise RuntimeError('Previous checkpoint epoch does not match the planned segment')
    segment['train']['max_epoch'] = epoch
    segment_path = control / f'train_{epoch}.yaml'
    segment_path.write_text(yaml.safe_dump(segment, sort_keys=False))
    run('main.py', '-c', str(segment_path))
    run('main.py', '-c', str(path), '-t', '--model_name', str(epoch))
    base = str(Path(config['exp_dir']))
    command = ['-m', 'utils.evaluate_metrics', '-d', dataset, '-e', '-', '--exp_subdir', '-',
               '--base-dir', base, '--data-dir', str(data_root),
               '--start_epoch', '50', '--end_epoch', str(epoch), '--step', '50']
    if dataset == 'Ego2':
        command += ['--stats', 'emd_degree', 'emd_clustering', 'emd_4orbits']
    run(*command)
