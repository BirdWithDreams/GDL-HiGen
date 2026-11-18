"""Score saved SBM checkpoints while the managed training job is running."""

import argparse
import os
import pickle
import subprocess
import time
from pathlib import Path

import yaml

from run_sbm_higen_candidate import SAMPLING_SEEDS, sample_scores, write_json
from utils.wandb_logging import track_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-output', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--service', required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = yaml.safe_load((args.training_output / 'training.yaml').read_text())
    source = Path(config['test']['test_model_dir'])
    snapshots = output / 'snapshots'
    snapshots.mkdir()
    config['test']['test_model_dir'] = str(snapshots)
    config['exp_dir'] = str(output / 'models')
    reference_path = Path(config['dataset']['data_path']) / 'DEV_TEST/SBM/DEV_graphs_SBM.pickle'
    with reference_path.open('rb') as file:
        reference = pickle.load(file)

    os.environ['WANDB_NAME'] = 'sbm-higen-live-validation'
    validation = []
    interval = config['train']['snapshot_epoch']
    with track_run('live_validation', output, {'dataset': 'SBM', 'sampling_seeds': SAMPLING_SEEDS}) as tracking:
        for epoch in range(interval, config['train']['max_epoch'] + 1, interval):
            filename = f'model_snapshot_{epoch:07d}.pth'
            while True:
                # The training epoch summary is written after the checkpoint closes.
                log = args.training_output.with_name(args.training_output.name + '-error.log')
                if (source / filename).is_file() and f'NLL Loss @ epoch {epoch:04d}=' in log.read_text(errors='replace'):
                    break
                state = subprocess.run(['supervisorctl', 'status', args.service], capture_output=True, text=True)
                if 'RUNNING' not in state.stdout:
                    raise RuntimeError(f'Training ended before checkpoint {epoch}: {state.stdout.strip()}')
                time.sleep(30)
            (snapshots / filename).symlink_to((source / filename).resolve())
            row = sample_scores(config, output, 'validation', epoch, reference)
            validation.append(row)
            write_json(output / 'validation.json', validation)
            print(f'Validation epoch {epoch}: {row["mean"]}', flush=True)
            if tracking is not None:
                tracking.log({'epoch': epoch, **{f'validation/{key}': value for key, value in row['mean'].items()}})


if __name__ == '__main__':
    main()
