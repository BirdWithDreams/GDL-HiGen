import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.global_ordering import resume_study as restart


class GlobalResumeTests(unittest.TestCase):
    def test_reused_evaluation_requires_matching_checkpoint_and_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            training, evaluation, reference = root / 'training', root / 'evaluation', root / 'reference'
            model = training / 'checkpoints/enzyme/-seed_1234'
            model.mkdir(parents=True)
            evaluation.mkdir()
            reference.mkdir()
            hashes = {}
            for epoch in restart.EPOCHS:
                checkpoint = model / f'model_snapshot_{epoch:07}.pth'
                checkpoint.write_bytes(str(epoch).encode())
                hashes[str(epoch)] = restart.sha256(checkpoint)
            (evaluation / 'resume_evaluation_provenance.json').write_text(json.dumps({'training_run': str(training), 'checkpoint_sha256': hashes}))
            for path in (evaluation, reference):
                (path / 'audit.json').write_text(json.dumps({'settings': {'kernel': 'tv'}, 'split': {'counts': 3}}))
            with patch.object(restart, 'finished_evaluation', return_value=True), patch.object(restart, 'reference_path', return_value=reference):
                self.assertTrue(restart._evaluation_matches(evaluation, root, training, 1234, resumed=True))
                (model / 'model_snapshot_0000400.pth').write_bytes(b'changed')
                self.assertFalse(restart._evaluation_matches(evaluation, root, training, 1234, resumed=True))
                (model / 'model_snapshot_0000400.pth').write_bytes(b'400')
                (evaluation / 'audit.json').write_text(json.dumps({'settings': {'kernel': 'other'}, 'split': {'counts': 3}}))
                with self.assertRaisesRegex(ValueError, 'differs from BFSDC'):
                    restart._evaluation_matches(evaluation, root, training, 1234, resumed=True)

    def test_reuses_completed_and_restarts_only_unfinished(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            study, baseline, cache = root / 'study', root / 'baseline', root / 'cache'
            for path in (study, baseline, cache, root / 'reports', root / 'experiments/global_ordering'):
                path.mkdir(parents=True, exist_ok=True)
            (root / 'CHANGELOG.md').write_text('# Log\n')
            (root / 'experiments/global_ordering/run_study.py').write_text('# launcher\n')
            (study / 'global_input_config.yaml').write_text('config: true\n')
            (cache / 'config.yaml').write_text('config: true\n')
            (study / 'study.json').write_text(json.dumps({'status': 'interrupted'}))
            for seed in restart.SEEDS:
                run = study / 'train_global' / f'seed_{seed}'
                run.mkdir(parents=True)
                if seed != 1235:
                    (run / 'complete').touch()
                reference = baseline / f'eval_bfsdc_{seed}'
                reference.mkdir()
                result = {'selected_epoch': 400, 'test': [{'scores': {m: .1 for m in restart.METRICS}} for _ in restart.SEEDS]}
                (reference / 'results.json').write_text(json.dumps(result))
            partial = study / 'train_global/seed_1235/partial.pth'
            partial.write_bytes(b'keep')
            commands = []
            def fake_run(command, log):
                commands.append(command)
                output = Path(command[command.index('--output') + 1])
                if 'train_seeds.py' in command[1]:
                    seed = int(command[command.index('--seeds') + 1])
                    run = output / f'seed_{seed}'
                    run.mkdir(parents=True)
                    (run / 'complete').touch()
                else:
                    output.mkdir(parents=True)
                    (output / 'complete').touch()
                    result = {'selected_epoch': 400, 'test': [{'scores': {m: .1 for m in restart.METRICS}} for _ in restart.SEEDS]}
                    (output / 'results.json').write_text(json.dumps(result))
            def training_complete(path):
                return (Path(path) / 'complete').exists()
            def evaluation_complete(path, baseline_arg, training, seed, resumed):
                return (Path(path) / 'complete').exists()
            def fake_reference(baseline_arg, kind, seed):
                return baseline / f'eval_bfsdc_{seed}'
            with patch.object(restart, 'ROOT', root), patch.object(restart, '_verify_study', return_value={'status': 'interrupted'}), \
                 patch.object(restart, '_check_run'), patch.object(restart, 'completed_training', side_effect=training_complete), \
                 patch.object(restart, '_evaluation_matches', side_effect=evaluation_complete), \
                 patch.object(restart, 'reference_path', side_effect=fake_reference), \
                 patch.object(restart, 'run_command', side_effect=fake_run), patch.object(restart, 'sha256', return_value='hash'):
                restart.resume_study(study, baseline, cache)
            trains = [x for x in commands if 'train_seeds.py' in x[1]]
            evals = [x for x in commands if 'evaluate_checkpoints.py' in x[1]]
            self.assertEqual(len(trains), 1)
            self.assertEqual(trains[0][trains[0].index('--seeds') + 1], '1235')
            self.assertEqual(len(evals), 3)
            self.assertEqual(partial.read_bytes(), b'keep')
            state = json.loads((study / 'study.json').read_text())
            self.assertEqual(state['status'], 'completed')
            resumed = json.loads(Path(state['resume_state']).read_text())
            self.assertEqual(resumed['training']['global_1234'], str(study / 'train_global/seed_1234'))
            self.assertIn('resume_attempts/global_1235_0001', resumed['training']['global_1235'])

    def test_refuses_unfinished_and_changed_studies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            baseline, cache, study = root / 'baseline', root / 'cache', root / 'study'
            for path in (baseline, cache, study): path.mkdir()
            state = {'status': 'completed', 'reference_study': str(baseline), 'global_cache': str(cache),
                     'seeds': {'split': 1234, 'training': list(restart.SEEDS), 'permutation': 5678, 'generation': list(restart.SEEDS)},
                     'epochs': list(restart.EPOCHS)}
            (study / 'study.json').write_text(json.dumps(state))
            with self.assertRaisesRegex(ValueError, 'already completed'):
                restart._verify_study(study, baseline, cache)
            state['status'] = 'interrupted'
            (study / 'study.json').write_text(json.dumps(state))
            (study / 'global_input_config.yaml').write_text('old')
            (cache / 'config.yaml').write_text('new')
            with self.assertRaisesRegex(ValueError, 'configuration changed'):
                restart._verify_study(study, baseline, cache)


if __name__ == '__main__':
    unittest.main()
