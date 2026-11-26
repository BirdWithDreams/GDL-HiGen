"""Replay one prespecified model per condition; recompute every run's metrics."""
import hashlib
import json
import lzma
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

from utils.structural_metrics import compare_graph_sets


if __name__ == '__main__':
    root = Path('reports/ws-multiseed-2026-11-13')
    protocol = json.loads((root / 'protocol.json').read_text())
    audit = json.loads((root / 'dataset-audit.json').read_text())
    results = {}
    for run in protocol['runs']:
        name = f'{run["condition"]}-seed{run["training_seed"]}'
        directory = Path(run['run_dir'])
        original = directory / '-generation60/gen_graphs_epoch_0000030.pickle.xz'
        checksum = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        before = checksum(original)
        replay = {'performed': False}
        if run['replicate'] == 1:
            argv = [sys.executable, '-u', '-B', 'main.py', '-c', str(directory / 'config.yaml'),
                    '--gpu', '-1', '--test', '--model_name', '30', '--tag', 'replay60']
            tick = time.perf_counter()
            with (root / f'{name}-replay.log').open('w') as stream:
                subprocess.run(argv, check=True, stdout=stream, stderr=subprocess.STDOUT, timeout=90,
                               env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                                        MPLBACKEND='Agg', MPLCONFIGDIR='/tmp/higen-matplotlib'))
            assert checksum(directory / '-replay60/gen_graphs_epoch_0000030.pickle.xz') == before
            replay = {'performed': True, 'byte_identical': True, 'argv': argv,
                      'seconds': time.perf_counter() - tick}
        with lzma.open(original, 'rb') as stream:
            weighted = pickle.load(stream)
        cache = Path(audit[run['condition']]['cache_path'])
        with (cache / 'raw_graphs.pickle').open('rb') as stream:
            raw = pickle.load(stream)
        manifest = json.loads((cache / 'manifest.json').read_text())
        reference = [raw[i] for i in manifest['splits']['test']]
        metrics = compare_graph_sets(reference, [hg[-1] for hg in weighted])
        archived = json.loads((root / f'{name}-evaluation.json').read_text())
        assert all(archived[key] == value for key, value in metrics.items())
        assert checksum(original) == before
        results[name] = {'weighted_sha256': before, 'metrics_exactly_recomputed': True,
                         'weighted_artifact_unchanged': True, 'generation_replay': replay}
        (root / 'reproducibility.json').write_text(json.dumps(results, indent=2)+'\n')
        print(name, 'metrics reproduce; replay:', replay['performed'], flush=True)
