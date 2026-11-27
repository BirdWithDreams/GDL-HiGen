import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import run_record


class RunRecordTests(unittest.TestCase):
    def test_snapshots_identity_and_post_run(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ('utils', 'scripts', 'configs'):
                (root / name).mkdir()
            (root / 'main.py').write_text('print(1)\n')
            (root / 'utils' / 'untracked.py').write_text('value = 1\n')
            (root / 'utils' / '.private.py').write_text('private\n')
            cache = root / 'cache'
            cache.mkdir()
            (cache / 'split_manifest.json').write_text('{"seed": 1234}')
            cached = cache / 'graph.p'
            cached.write_bytes(b'graph one')
            config = root / 'config.yaml'
            config.write_text('seed: 7\n')
            with patch.object(run_record, 'ROOT', root), patch.object(run_record, 'git', return_value='test\n'):
                first = run_record.snapshot(root / 'first', config, cache, ['python', 'main.py'], {'training': 7, 'permutation': 3}, -1)
                self.assertIn('utils/untracked.py', first['source_files'])
                self.assertNotIn('utils/.private.py', first['source_files'])
                with self.assertRaises(FileExistsError):
                    run_record.snapshot(root / 'first', config, cache, [], {}, -1)
                cached.write_bytes(b'graph two')
                second = run_record.snapshot(root / 'second', config, cache, ['python', 'main.py'], {'training': 7, 'permutation': 4}, -1)
                self.assertNotEqual(first['cache_inventory_sha256'], second['cache_inventory_sha256'])
                self.assertNotEqual(first['seed_roles'], second['seed_roles'])
                model = root / 'model'
                model.mkdir()
                (model / 'model_snapshot_0000001.pth').write_bytes(b'checkpoint')
                (model / 'config_1.yaml').write_text('device: cpu\n')
                order = root / 'loaded.json'
                order.write_text('{"device":"cpu","splits":{}}')
                run_record.finish(root / 'first', model, order, 0)
                post = json.loads((root / 'first/post_run/record.json').read_text())
                self.assertEqual(list(post['checkpoint_sha256'].values()), [run_record.sha256(model / 'model_snapshot_0000001.pth')])
                self.assertEqual(post['loader_order_sha256'], run_record.sha256(order))
                with self.assertRaises(FileExistsError):
                    run_record.finish(root / 'first', model, order, 0)


if __name__ == '__main__':
    unittest.main()
