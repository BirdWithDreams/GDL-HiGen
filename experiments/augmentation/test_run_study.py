import json
import hashlib
import importlib.metadata
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from experiments.augmentation import run_study


class StudyRestartTest(unittest.TestCase):
    def test_coordinator_covers_all_six_cells_and_resumes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output = root / 'study'
            seen = []

            def training(directory, seed, augmentation, frozen):
                directory.mkdir(parents=True, exist_ok=True)
                seen.append((directory.parent.name, seed, augmentation))
                return directory / 'training'

            def evaluation(directory, run, seed):
                return directory / 'evaluation'

            def conditional(directory, run, evaluation_path, seed, inputs):
                return {'clean': {'path': str(directory / 'conditional.json'), 'sha256': 'fixture'}}

            args = ['run_study', '--inputs', str(root / 'inputs'), '--output', str(output)]
            with patch('sys.argv', args), patch.object(run_study, 'freeze', return_value={'source': {}}), \
                    patch.object(run_study, 'run_model', side_effect=training), \
                    patch.object(run_study, 'run_evaluation', side_effect=evaluation), \
                    patch.object(run_study, 'run_conditional', side_effect=conditional):
                run_study.main()
                run_study.main()
            expected = [('control', seed, None) for seed in run_study.TRAIN_SEEDS]
            expected += [('augmented', seed, aug) for seed, aug in zip(run_study.TRAIN_SEEDS, run_study.AUG_SEEDS)]
            self.assertEqual(seen, expected * 2)
            self.assertEqual(len(list(output.glob('*/seed_*/completed.json'))), 6)

    def test_evaluation_receipt_detects_changed_samples(self):
        import yaml
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            validation = {str(epoch): [{'seed': seed, 'scores': {m: epoch / 1000 for m in run_study.METRICS}}
                                      for seed in run_study.TRAIN_SEEDS] for epoch in run_study.EPOCHS}
            results = {'epochs': list(run_study.EPOCHS), 'seeds': list(run_study.TRAIN_SEEDS),
                       'selected_epoch': 400, 'kernel': 'gaussian_tv', 'validation': validation,
                       'test': validation['400']}
            entry = {'generation': {'requested': 112, 'returned_records': 112, 'empty': 0,
                                     'none_or_missing_leaf': 0}, 'orbit': {'failed': 0}}
            audit = {'settings': run_study.evaluation_settings(yaml.safe_load(run_study.CONFIG.read_text())),
                     'runs': [entry] * 15}
            (directory / 'results.json').write_text(json.dumps(results))
            (directory / 'audit.json').write_text(json.dumps(audit))
            files = [directory / 'results.json', directory / 'audit.json']
            for epoch in run_study.EPOCHS:
                for seed in run_study.TRAIN_SEEDS:
                    folder = directory / f'epoch_{epoch}_seed_{seed}'
                    folder.mkdir()
                    sample = folder / f'gen_graphs_epoch_{epoch:07}.pickle.xz'
                    sample.write_bytes(b'fixture')
                    files.append(sample)
            binding = {'training': 'fixture', 'checkpoint_sha256': {'400': 'fixture'}}
            run_study.write(directory / 'binding.json', {'binding': binding,
                            'files': {str(p.relative_to(directory)): run_study.digest(p) for p in files}})
            self.assertTrue(run_study.verified_evaluation(directory, binding))
            files[-1].write_bytes(b'changed')
            with self.assertRaises(ValueError):
                run_study.verified_evaluation(directory, binding)

    def test_training_receipt_checks_inputs_and_checkpoint_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            destination = root / 'runs'
            subprocess.run([sys.executable, str(run_study.ROOT / 'scripts/train_seeds.py'),
                            '--config', str(run_study.CONFIG), '--seeds', '1234',
                            '--augmentation-seeds', '9101', '--output', str(destination), '--prepare-only'],
                           cwd=run_study.ROOT, check=True, stdout=subprocess.DEVNULL)
            run = destination / 'seed_1234'
            model = run / 'checkpoints/enzyme/-seed_1234'
            model.mkdir(parents=True)
            for epoch in run_study.EPOCHS:
                (model / f'model_snapshot_{epoch:07}.pth').write_bytes(f'fixture-{epoch}'.encode())
            splits = json.loads((run_study.SOURCE / 'split_manifest.json').read_text())['splits']
            loader = root / 'loaded.json'
            loader.write_text(json.dumps({'device': 'cpu', 'splits': {
                split: [{'id': gid} for gid in ids] for split, ids in splits.items()}}))
            runtime = root / 'runtime.yaml'
            runtime.write_text((run / 'input.yaml').read_text())
            from run_record import finish
            finish(run / 'provenance', model, loader, 0, runtime)
            packages = sorted(f'{d.metadata.get("Name", "unknown")}=={d.version}' for d in importlib.metadata.distributions())
            frozen = {'source': {str(p.relative_to(run_study.ROOT)): run_study.digest(p) for p in run_study.source_files()},
                      'packages_sha256': hashlib.sha256('\n'.join(packages).encode()).hexdigest(),
                      'platform': platform.platform(), 'python': sys.version}
            self.assertTrue(run_study.valid_training(run, 1234, 9101, frozen))
            (model / 'model_snapshot_0000400.pth').write_bytes(b'tampered')
            self.assertFalse(run_study.valid_training(run, 1234, 9101, frozen))

    def test_conditional_restart_preserves_attempts_and_reuses_results(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'source'
            source.mkdir()
            (source / 'split_manifest.json').write_text(json.dumps({'splits': {'test': ['g1']}}))
            run = root / 'run'
            run.mkdir()
            (run / 'input.yaml').write_text('test: value\n')
            model = run / 'checkpoints/enzyme/-seed_1234'
            model.mkdir(parents=True)
            checkpoint = model / 'model_snapshot_0000400.pth'
            checkpoint.write_bytes(b'checkpoint')
            evaluation = root / 'eval'
            evaluation.mkdir()
            (evaluation / 'results.json').write_text(json.dumps({'selected_epoch': 400}))
            output = root / 'cell'
            output.mkdir()
            inputs = root / 'inputs'
            calls = []

            def fake_command(command, log):
                calls.append(command)
                log.write_text('executed')
                dest = Path(command[command.index('--output') + 1])
                cache = Path(command[command.index('--cache') + 1])
                dest.write_text(json.dumps({'phase': 'test', 'scoring_batch_size': 1,
                    'checkpoint_sha256': run_study.digest(checkpoint), 'cache': str(cache),
                    'graphs': [{'graph_id': 'g1', 'conditional_loss_sum': 2.0,
                                'loss_per_leaf_node': 1.0, 'components': {'part': 2.0}}]}))

            with patch.object(run_study, 'SOURCE', source), patch.object(run_study, 'run_command', fake_command):
                first = run_study.run_conditional(output, run, evaluation, 1234, inputs)
                self.assertEqual(len(calls), 13)
                self.assertEqual(first, run_study.run_conditional(output, run, evaluation, 1234, inputs))
                self.assertEqual(len(calls), 13)
                old = Path(first['clean']['path'])
                old.write_text('{}')
                # An incomplete result is preserved and replaced in a new attempt.
                second = run_study.run_conditional(output, run, evaluation, 1234, inputs)
                self.assertEqual(len(calls), 14)
                self.assertNotEqual(second['clean']['path'], first['clean']['path'])
                self.assertTrue(old.exists())


if __name__ == '__main__':
    unittest.main()
