"""Run Enzyme and SBM reproductions concurrently, variants sequentially."""
import concurrent.futures
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / 'exp' / 'vast-runs'
LOGS.mkdir(parents=True, exist_ok=True)


def run(dataset, variant, step, args):
    log = LOGS / f'{dataset}_{variant}_{step}.log'
    print(f'{datetime.datetime.now().isoformat()} starting {dataset} {variant} {step}', flush=True)
    with log.open('w', encoding='utf-8') as output:
        subprocess.run([sys.executable, '-u', *args], cwd=ROOT, stdout=output,
                       stderr=subprocess.STDOUT, check=True)
    print(f'{datetime.datetime.now().isoformat()} finished {dataset} {variant} {step}', flush=True)


def dataset_job(dataset):
    epoch = 1000 if dataset == 'enzyme' else 5000
    for variant in ('higen', 'higen_m'):
        config = f'configs/reproduce_{dataset}_{variant}.yaml'
        run(dataset, variant, 'train', ['main.py', '-c', config])
        if variant == 'higen':
            run(dataset, variant, 'references', ['main.py', '-c', config, '--draw_training'])
        run(dataset, variant, 'generate', ['main.py', '-c', config, '-t', '--model_name', str(epoch)])
        run(dataset, variant, 'evaluate', ['-m', 'utils.evaluate_metrics', '-d', dataset,
            '-e', '-', '--exp_subdir', '-', '--base-dir', f'exp/reproduction/{variant}',
            '--data-dir', 'data', '--start_epoch', str(epoch), '--end_epoch', str(epoch), '--step', '1'])


def main():
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {pool.submit(dataset_job, dataset): dataset for dataset in ('enzyme', 'SBM')}
        for future in concurrent.futures.as_completed(jobs):
            dataset = jobs[future]
            try:
                future.result()
                results[dataset] = 'complete'
            except Exception:
                results[dataset] = 'failed'
                traceback.print_exc()
    (LOGS / 'result.json').write_text(json.dumps(results, indent=2) + '\n')
    return 0 if all(result == 'complete' for result in results.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
