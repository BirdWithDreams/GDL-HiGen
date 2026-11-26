"""Bounded, fixed-protocol run; defer all test evaluation until all checkpoints exist."""
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

import numpy as np
import yaml


REPORT = Path('reports/ws-preliminary-2026-11-13')
LABELS = ('p000', 'p010', 'p100')


def command(argv, logfile, records):
    started = time.perf_counter()
    with (REPORT / logfile).open('w') as stream:
        result = subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT,
                                timeout=180, env=dict(os.environ, OMP_NUM_THREADS='1',
                                OPENBLAS_NUM_THREADS='1', MPLBACKEND='Agg',
                                MPLCONFIGDIR='/tmp/higen-matplotlib'))
    records.append({'argv': argv, 'log': logfile, 'seconds': time.perf_counter() - started,
                    'returncode': result.returncode})
    (REPORT / 'commands.json').write_text(json.dumps(records, indent=2) + '\n')
    if result.returncode:
        raise RuntimeError(f'Failed command; inspect {REPORT / logfile}')
    print(f'{logfile}: succeeded in {records[-1]["seconds"]:.2f}s', flush=True)


if __name__ == '__main__':
    REPORT.mkdir(parents=True, exist_ok=True)
    configs = [yaml.safe_load(Path(f'configs/ws_preliminary/higen_ws_{label}.yaml').read_text())
               for label in LABELS]
    for cfg in configs:
        assert cfg['model'] == configs[0]['model']
        assert cfg['train'] == configs[0]['train']
        assert cfg['test'] == configs[0]['test']
        assert cfg['train']['max_epoch'] == cfg['train']['snapshot_epoch'] == 20
        assert cfg['test']['num_test_gen'] == 30
        for key in ('node_order', 'coarsening_alg', 'num_levels', 'max_num_nodes_all',
                    'train_ratio', 'dev_ratio', 'split_seed', 'coarsening_seed'):
            assert cfg['dataset'][key] == configs[0]['dataset'][key]
    records = []
    # No evaluation or adaptive checkpoint choice inside this loop.
    for label, cfg in zip(LABELS, configs):
        run = Path('exp/ws_preliminary') / cfg['dataset']['name'] / '-fixed240'
        if (run / 'model_snapshot_0000020.pth').exists():
            raise RuntimeError(f'Refusing to overwrite completed controlled run: {run}')
        command([sys.executable, '-B', 'main.py', '-c', f'configs/ws_preliminary/higen_ws_{label}.yaml',
                 '--gpu', '-1', '--tag', 'fixed240'], f'{label}-train.log', records)
        with (run / 'train_stats.p').open('rb') as stream:
            stats = pickle.load(stream)
        assert stats['optimizer_steps'] == 240
        assert len(stats['train_loss']) == 240 and np.isfinite(stats['train_loss']).all()
        command([sys.executable, '-B', 'main.py', '-c', str(run / 'config.yaml'), '--gpu', '-1',
                 '--test', '--model_name', '20', '--tag', 'generation30'],
                f'{label}-generate.log', records)
    for label, cfg in zip(LABELS, configs):
        generated = Path('exp/ws_preliminary') / cfg['dataset']['name'] / '-fixed240/-generation30/gen_graphs_epoch_0000020.pickle.xz'
        command([sys.executable, '-B', '-m', 'scripts.evaluate_ws', '--config',
                 f'configs/ws_preliminary/higen_ws_{label}.yaml', '--generated', str(generated)],
                f'{label}-evaluation.json', records)
