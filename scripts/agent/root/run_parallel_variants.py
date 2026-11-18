"""Train the two HiGen-m variants while the existing queue continues."""
import concurrent.futures
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / 'exp/vast-runs'
STATE = LOGS / 'parallel-variants'
STATE.mkdir(parents=True, exist_ok=True)


def train(dataset):
    config = f'configs/reproduce_{dataset}_higen_m.yaml'
    env = os.environ.copy()
    env['HIGEN_PARALLEL_WORKER'] = '1'
    code = 1
    try:
        with (LOGS / f'{dataset}_higen_m_parallel_train.log').open('w', encoding='utf-8') as log:
            code = subprocess.run([sys.executable, '-u', 'main.py', '-c', config], cwd=ROOT,
                                  env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    finally:
        tmp = STATE / f'{dataset}.exit.tmp'
        tmp.write_text(str(code) + '\n')
        tmp.replace(STATE / f'{dataset}.exit')
    print(f'{dataset} HiGen-m training exited with {code}', flush=True)
    return code


if __name__ == '__main__':
    for dataset in ('enzyme', 'SBM'):
        marker = STATE / f'{dataset}.registered'
        if marker.exists() or (STATE / f'{dataset}.exit').exists():
            raise SystemExit(f'Refusing to overwrite existing parallel-run state: {dataset}')
    for dataset in ('enzyme', 'SBM'):
        (STATE / f'{dataset}.registered').write_text('higen-parallel-variants\n')
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        codes = list(pool.map(train, ('enzyme', 'SBM')))
    sys.exit(0 if all(code == 0 for code in codes) else 1)
