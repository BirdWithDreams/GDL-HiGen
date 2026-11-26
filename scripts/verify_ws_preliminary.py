"""Repeat generation/evaluation without training; audit immutable weighted outputs."""
import hashlib
import json
import lzma
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

import yaml
from easydict import EasyDict

from utils.dataset.watts_strogatz import prepare_cache
from utils.structural_metrics import compare_graph_sets


if __name__ == '__main__':
    root = Path('reports/ws-preliminary-2026-11-13')
    results = {}
    for label in ('p000', 'p010', 'p100'):
        cfg = EasyDict(yaml.safe_load(Path(f'configs/ws_preliminary/higen_ws_{label}.yaml').read_text()))
        prepare_cache(cfg)
        run = Path('exp/ws_preliminary') / cfg.dataset.name / '-fixed240'
        argv = [sys.executable, '-B', 'main.py', '-c', str(run / 'config.yaml'), '--gpu', '-1',
                '--test', '--model_name', '20', '--tag', 'reproducibility30']
        started = time.perf_counter()
        with (root / f'{label}-generation-repeat.log').open('w') as stream:
            subprocess.run(argv, check=True, stdout=stream, stderr=subprocess.STDOUT, timeout=60,
                           env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                                    MPLBACKEND='Agg', MPLCONFIGDIR='/tmp/higen-matplotlib'))
        elapsed = time.perf_counter() - started
        original = run / '-generation30/gen_graphs_epoch_0000020.pickle.xz'
        repeated = run / '-reproducibility30/gen_graphs_epoch_0000020.pickle.xz'
        checksum = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        before = checksum(original)
        assert before == checksum(repeated)
        with lzma.open(original, 'rb') as stream:
            weighted = pickle.load(stream)
        cache = Path(cfg.dataset.data_path)
        manifest = json.loads((cache / 'manifest.json').read_text())
        with (cache / 'raw_graphs.pickle').open('rb') as stream:
            raw = pickle.load(stream)
        reference = [raw[i] for i in manifest['splits']['test']]
        comparison = compare_graph_sets(reference, [hg[-1] for hg in weighted])
        archived = json.loads((root / f'{label}-evaluation.json').read_text())
        for key, value in comparison.items():
            assert archived[key] == value, key
        assert checksum(original) == before
        results[label] = {'generation_argv': argv, 'generation_repeat_seconds': elapsed,
                          'weighted_output_sha256': before,
                          'generation_byte_identical': True, 'evaluation_exactly_reproduced': True,
                          'weighted_file_unchanged_after_projection': True}
        print(label, 'generation and evaluation reproduce exactly', flush=True)
    (root / 'reproducibility.json').write_text(json.dumps(results, indent=2) + '\n')
