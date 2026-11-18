"""Train and evaluate a fresh Enzyme HiGen-m configuration against the prior run."""
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / 'exp/vast-runs'
CONFIG = 'configs/reproduce_enzyme_higen_m_paper.yaml'
LOGS.mkdir(parents=True, exist_ok=True)


def run(step, args):
    print(f'Starting {step}', flush=True)
    with (LOGS / f'enzyme_higen_m_paper_{step}.log').open('x', encoding='utf-8') as log:
        subprocess.run([sys.executable, '-u', *args], cwd=ROOT, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    print(f'Finished {step}', flush=True)


if __name__ == '__main__':
    if (ROOT / 'exp/reproduction/higen_m_paper/enzyme/-').exists():
        raise SystemExit('Refusing to overwrite an existing paper experiment')
    run('train', ['main.py', '-c', CONFIG])
    run('generate', ['main.py', '-c', CONFIG, '-t', '--model_name', '1000'])
    run('evaluate', ['-m', 'utils.evaluate_metrics', '-d', 'enzyme', '-e', '-',
                     '--exp_subdir', '-', '--base-dir', 'exp/reproduction/higen_m_paper',
                     '--data-dir', 'data', '--start_epoch', '1000', '--end_epoch', '1000', '--step', '1'])
    metrics = ('emd_degree', 'emd_clustering', 'emd_4orbits')
    comparison = {}
    for name, variant in [('previous', 'higen_m'), ('paper_activation_lr', 'higen_m_paper')]:
        path = ROOT / f'exp/reproduction/{variant}/enzyme/-/-/emmd_log.pickle'
        with path.open('rb') as f:
            data = pickle.load(f)['out_dict']['out_test'][1000]
        comparison[name] = {key: float(data[key]) for key in metrics}
    comparison['paper_table_1'] = dict(zip(metrics, (0.027, 0.157, 0.0012)))
    comparison['note'] = 'Final epoch 1000; same saved test set and evaluator; lower is better.'
    path = LOGS / 'enzyme_higen_m_paper_comparison.json'
    with path.open('x', encoding='utf-8') as f:
        json.dump(comparison, f, indent=2)
        f.write('\n')
    print(json.dumps(comparison, indent=2), flush=True)
