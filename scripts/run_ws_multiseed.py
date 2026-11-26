"""Sequential, bounded nine-model validation. No adaptive test-set decisions."""
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

import numpy as np
import yaml


ROOT = Path('reports/ws-multiseed-2026-11-13')
ENV = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
           MPLBACKEND='Agg', MPLCONFIGDIR='/tmp/higen-matplotlib')


def command(argv, name, records, timeout=300):
    tick = time.perf_counter()
    code, failure = None, None
    try:
        with (ROOT / name).open('w') as stream:
            code = subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT,
                                  timeout=timeout, env=ENV).returncode
    except subprocess.TimeoutExpired:
        failure = f'Timeout after {timeout}s'
    records.append({'argv': argv, 'log': name, 'seconds': time.perf_counter() - tick,
                    'returncode': code, 'failure': failure})
    (ROOT / 'commands.json').write_text(json.dumps(records, indent=2) + '\n')
    if code != 0 or failure:
        raise RuntimeError(f'{name} failed ({code}, {failure}); inspect recorded log. No run excluded.')
    print(name, 'succeeded', round(records[-1]['seconds'], 2), 'seconds', flush=True)


if __name__ == '__main__':
    protocol = json.loads((ROOT / 'protocol.json').read_text())
    audit = json.loads((ROOT / 'dataset-audit.json').read_text())
    assert set(audit) == {'p000', 'p010', 'p100'}
    configs = [yaml.safe_load(Path(run['config']).read_text()) for run in protocol['runs']]
    baseline = yaml.safe_load(Path('configs/ws_preliminary/higen_ws_p010.yaml').read_text())
    assert len({c['seed'] for c in configs}) == 9
    assert len({c['test']['sampling_seed'] for c in configs}) == 9
    for cfg in configs:
        assert cfg['model'] == baseline['model']
        assert cfg['train'] == configs[0]['train']
        assert cfg['train']['max_epoch'] == cfg['train']['snapshot_epoch'] == 30
        assert cfg['test']['num_test_gen'] == 60 and cfg['test']['batch_size'] == 1
        assert cfg['dataset']['ws']['num_graphs'] == 120
        assert cfg['dataset']['train_ratio'] == .7 and cfg['dataset']['dev_ratio'] == .1
        for key in ('coarsening_alg', 'num_levels', 'node_order', 'max_num_nodes_all',
                    'num_subgraph_batch', 'num_bigraph_batch', 'no_self_edge'):
            assert cfg['dataset'][key] == baseline['dataset'][key]
    records = []
    for run in protocol['runs']:
        path = Path(run['run_dir'])
        if path.exists():
            raise RuntimeError(f'Refusing to overwrite existing experiment: {path}')
        name = f'{run["condition"]}-seed{run["training_seed"]}'
        command([sys.executable, '-u', '-B', 'main.py', '-c', run['config'], '--gpu', '-1',
                 '--tag', f'seed{run["training_seed"]}'], name + '-train.log', records)
        with (path / 'train_stats.p').open('rb') as stream:
            stats = pickle.load(stream)
        assert stats['optimizer_steps'] == 1260 and len(stats['train_loss']) == 1260
        assert len(stats['epoch_mean_loss']) == 30 and np.isfinite(stats['train_loss']).all()
        command([sys.executable, '-u', '-B', 'main.py', '-c', str(path / 'config.yaml'), '--gpu', '-1',
                 '--test', '--model_name', '30', '--tag', 'generation60'], name + '-generate.log', records)
    # Open held-out comparisons only after the fixed models and generated sets exist.
    for run in protocol['runs']:
        name = f'{run["condition"]}-seed{run["training_seed"]}'
        graphfile = str(Path(run['run_dir']) / '-generation60/gen_graphs_epoch_0000030.pickle.xz')
        command([sys.executable, '-B', '-m', 'scripts.evaluate_ws', '--config', run['config'],
                 '--generated', graphfile], name + '-evaluation.json', records, timeout=60)
