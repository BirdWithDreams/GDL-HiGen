import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from experiments.global_ordering import run_study


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class StudyPreflightTests(unittest.TestCase):
    def test_resumed_reference_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = root / 'resumed.json'
            state.write_text(json.dumps({'status': 'completed',
                                         'training': {'bfsdc_1234': '/tmp/example-train'},
                                         'evaluation': {'bfsdc_1234': '/tmp/example-eval'}}))
            (root / 'study.json').write_text(json.dumps({'status': 'completed', 'resume_state': str(state)}))
            self.assertEqual(run_study.reference_path(root, 'training', 1234), Path('/tmp/example-train'))
            self.assertEqual(run_study.reference_path(root, 'evaluation', 1234), Path('/tmp/example-eval'))

    def test_checks_baseline_source_cache_and_checkpoints(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base_cache = root / 'data/confirmatory_split/enzyme'
            base_cache.mkdir(parents=True)
            (base_cache / 'split_manifest.json').write_text('{}')
            (base_cache / 'train.p').write_bytes(b'base')
            source = root / 'utils/example.py'
            source.parent.mkdir()
            source.write_text('x=1\n')
            cache = root / 'global'
            (cache / 'enzyme').mkdir(parents=True)
            (cache / 'enzyme/train.p').write_bytes(b'permuted')
            snapshot = cache / 'preparation_source/utils/example.py'
            snapshot.parent.mkdir(parents=True)
            snapshot.write_text('x=1\n')
            perm = {'method': 'fixed_hierarchy_all_level', 'seed': 5678,
                    'source_manifest_sha256': sha(base_cache / 'split_manifest.json'),
                    'source_files': {'train.p': sha(base_cache / 'train.p')},
                    'preparation_source_sha256': {'utils/example.py': sha(source)}}
            (cache / 'permutations.json').write_text(json.dumps(perm))
            config = {'seed': 1234, 'exp_dir': 'unused', 'train': {'max_epoch': 1000, 'snapshot_epoch': 200},
                      'dataset': {'data_path': 'global'}, 'model': {'is_connected_graph': False}}
            (cache / 'config.yaml').write_text(yaml.safe_dump(config))
            inv = {'train.p': sha(cache / 'enzyme/train.p')}
            canonical = json.dumps(inv, sort_keys=True, separators=(',', ':')).encode()
            audit = {'arms': {'global_5678': {'cache_inventory_sha256': hashlib.sha256(canonical).hexdigest(),
                                                 'permutation_manifest_sha256': sha(cache / 'permutations.json')}}}
            (root / 'results').mkdir()
            (root / 'results/confirmatory_global_split_audit_20261117.json').write_text(json.dumps(audit))
            baseline = root / 'baseline'
            baseline.mkdir()
            (baseline / 'study.json').write_text('{"status":"completed"}')
            for seed in run_study.SEEDS:
                run = baseline / 'train_bfsdc' / f'seed_{seed}'
                prov = run / 'provenance/post_run'
                prov.mkdir(parents=True)
                (run / 'input.yaml').write_text(yaml.safe_dump(config))
                (prov.parent / 'record.json').write_text(json.dumps({'source_files': {'utils/example.py': sha(source)}}))
                model = run / 'checkpoints/enzyme' / f'-seed_{seed}'
                model.mkdir(parents=True)
                hashes = {}
                for epoch in run_study.EPOCHS:
                    cp = model / f'model_snapshot_{epoch:07}.pth'
                    cp.write_bytes(b'checkpoint')
                    hashes[str(cp.resolve())] = sha(cp)
                (prov / 'record.json').write_text(json.dumps({'checkpoint_sha256': hashes}))
                evaluation = baseline / f'eval_bfsdc_{seed}'
                evaluation.mkdir()
                (evaluation / 'results.json').write_text('{}')
                (evaluation / 'audit.json').write_text('{}')
            with patch.object(run_study, 'ROOT', root), patch.object(run_study, 'source_files', return_value=[source]):
                run_study.preflight(baseline, cache)
                (cache / 'enzyme/train.p').write_bytes(b'tampered')
                with self.assertRaisesRegex(ValueError, 'changed since independent audit'):
                    run_study.preflight(baseline, cache)
                (cache / 'enzyme/train.p').write_bytes(b'permuted')
                source.write_text('changed\n')
                with self.assertRaisesRegex(ValueError, 'Preparation source changed'):
                    run_study.preflight(baseline, cache)


if __name__ == '__main__':
    unittest.main()
