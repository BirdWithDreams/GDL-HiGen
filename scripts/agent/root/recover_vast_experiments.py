"""Resume the three OOM-interrupted runs and finish all four pipelines."""
import concurrent.futures
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / 'exp/vast-runs'
ready = {name: threading.Event() for name in ('enzyme', 'SBM')}
reference_ok = {name: False for name in ready}


def run(dataset, variant, step, args):
    print(f'{dataset} {variant}: {step}', flush=True)
    with (LOGS / f'{dataset}_{variant}_recovery_{step}.log').open('w') as log:
        subprocess.run([sys.executable, '-u', *args], cwd=ROOT, stdout=log,
                       stderr=subprocess.STDOUT, check=True)


def await_existing_enzyme():
    result = LOGS / 'parallel-variants/enzyme.exit'
    while not result.is_file():
        status = subprocess.run(['supervisorctl', 'status', 'higen-parallel-variants'],
                                capture_output=True, text=True)
        if status.returncode != 0 or not any(s in status.stdout for s in ('RUNNING', 'STARTING')):
            raise RuntimeError('Existing Enzyme HiGen-m job stopped without an exit marker')
        time.sleep(30)
    if int(result.read_text().strip()) != 0:
        raise RuntimeError('Existing Enzyme HiGen-m job failed; inspect its log')


def job(dataset, variant):
    config = f'configs/reproduce_{dataset}_{variant}.yaml'
    epoch = 1000 if dataset == 'enzyme' else 5000
    if variant == 'higen':
        try:
            run(dataset, variant, 'references', ['main.py', '-c', config, '--draw_training'])
            reference_ok[dataset] = True
        finally:
            ready[dataset].set()
    if dataset == 'enzyme' and variant == 'higen_m':
        await_existing_enzyme()
    else:
        snapshot = ROOT / f'exp/reproduction/{variant}/{dataset}/-/config.yaml'
        if not snapshot.is_file():
            raise FileNotFoundError(f'Resume configuration missing: {snapshot}')
        run(dataset, variant, 'train', ['main.py', '-c', str(snapshot)])
    run(dataset, variant, 'generate', ['main.py', '-c', config, '-t', '--model_name', str(epoch)])
    ready[dataset].wait()
    if not reference_ok[dataset]:
        raise RuntimeError(f'Reference export failed for {dataset}')
    run(dataset, variant, 'evaluate', ['-m', 'utils.evaluate_metrics', '-d', dataset,
        '-e', '-', '--exp_subdir', '-', '--base-dir', f'exp/reproduction/{variant}',
        '--data-dir', 'data', '--start_epoch', str(epoch), '--end_epoch', str(epoch), '--step', '1'])


def main():
    outcomes = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(job, dataset, variant): (dataset, variant)
                   for dataset in ('enzyme', 'SBM') for variant in ('higen', 'higen_m')}
        for future in concurrent.futures.as_completed(futures):
            dataset, variant = futures[future]
            key = f'{dataset}_{variant}'
            try:
                future.result()
                outcomes[key] = 'complete'
            except Exception:
                traceback.print_exc()
                outcomes[key] = 'failed'
    (LOGS / 'recovery-result.json').write_text(json.dumps(outcomes, indent=2) + '\n')
    return 0 if all(v == 'complete' for v in outcomes.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
