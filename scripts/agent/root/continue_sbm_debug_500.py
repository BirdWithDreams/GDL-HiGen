"""Continue the two managed 200-epoch SBM debug runs through epoch 500."""
import concurrent.futures
import pickle
from pathlib import Path
import subprocess
import sys
import time
import traceback
import yaml

ROOT = Path(__file__).resolve().parent
EPOCHS = (250, 300, 350, 400, 450, 500)


def call(*args):
    print('Running:', ' '.join(map(str, args)), flush=True)
    subprocess.run([sys.executable, '-u', *map(str, args)], cwd=ROOT, check=True)


def job(variant):
    config_path = Path(f'configs/debug_paper_SBM_{variant}_batch2.yaml')
    cfg = yaml.safe_load((ROOT / config_path).read_text())
    run_dir = ROOT / cfg['test']['test_model_dir']
    result_path = run_dir / '-' / 'emmd_log.pickle'
    service = f'higen-debug-sbm-{variant}-batch2'
    while True:
        status = subprocess.run(['supervisorctl', 'status', service], capture_output=True, text=True)
        state = status.stdout.strip()
        if 'EXITED' in state:
            break
        if not any(token in state for token in ('RUNNING', 'STARTING')):
            raise RuntimeError(f'Original {variant} job stopped before completion: {state}')
        time.sleep(30)
    if not result_path.is_file():
        raise FileNotFoundError(f'Missing epoch-200 evaluation: {result_path}')
    with result_path.open('rb') as f:
        results = pickle.load(f)['out_dict']
    if 200 not in results['out_dev'] or 200 not in results['out_test']:
        raise RuntimeError(f'The original {variant} job did not finish epoch-200 evaluation')
    control = ROOT / 'exp/debug-control/SBM' / f'{variant}_batch2_continue_500'
    control.mkdir(parents=True, exist_ok=False)
    for epoch in EPOCHS:
        with (run_dir / 'config.yaml').open() as f:
            segment = yaml.safe_load(f)
        if segment['train']['resume_epoch'] != epoch - 50:
            raise RuntimeError(f'{variant}: expected checkpoint {epoch-50}, got {segment["train"]["resume_epoch"]}')
        segment['train']['max_epoch'] = epoch
        segment_path = control / f'train_{epoch}.yaml'
        segment_path.write_text(yaml.safe_dump(segment, sort_keys=False))
        call('main.py', '-c', segment_path)
        call('main.py', '-c', config_path, '-t', '--model_name', str(epoch))
        call('-m', 'utils.evaluate_metrics', '-d', 'SBM', '-e', '-', '--exp_subdir', '-',
             '--base-dir', cfg['exp_dir'], '--data-dir', cfg['dataset']['data_path'],
             '--start_epoch', '50', '--end_epoch', str(epoch), '--step', '50')
        print(f'{variant}: epoch {epoch} evaluation complete', flush=True)


def main():
    failed = False
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {pool.submit(job, v): v for v in ('higen', 'higen_m')}
        for future in concurrent.futures.as_completed(jobs):
            try:
                future.result()
            except Exception:
                failed = True
                print(f'{jobs[future]} continuation failed', flush=True)
                traceback.print_exc()
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
