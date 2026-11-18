"""Avoid training a queued variant twice when a managed parallel run owns it."""
import os
from pathlib import Path
import subprocess
import time


def wait_for_parallel_variant(args):
    if os.environ.get('HIGEN_PARALLEL_WORKER') == '1' or any(x in args for x in ('-t', '--test', '--draw_training')):
        return False
    configs = {'reproduce_enzyme_higen_m.yaml': 'enzyme', 'reproduce_SBM_higen_m.yaml': 'SBM'}
    config = next((Path(args[i + 1]).name for i, arg in enumerate(args[:-1]) if arg in ('-c', '--config_file')), '')
    dataset = configs.get(config)
    if not dataset:
        return False
    folder = Path('exp/vast-runs/parallel-variants')
    if not (folder / f'{dataset}.registered').is_file():
        return False
    result = folder / f'{dataset}.exit'
    print(f'Waiting for separately managed {dataset} HiGen-m training.', flush=True)
    while not result.exists():
        state = subprocess.run(['supervisorctl', 'status', 'higen-parallel-variants'], capture_output=True, text=True)
        if state.returncode != 0 or not any(s in state.stdout for s in ('RUNNING', 'STARTING')):
            raise RuntimeError('Parallel variant job is not running and has not recorded a result: ' + state.stdout.strip())
        time.sleep(30)
    code = int(result.read_text().strip())
    if code:
        raise RuntimeError(f'Parallel {dataset} HiGen-m training failed with exit code {code}')
    print(f'Parallel {dataset} HiGen-m training completed; skipping duplicate training.', flush=True)
    return True
