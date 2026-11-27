import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from experiments import community_block_resume as resume


class ResumeTests(unittest.TestCase):
    def test_evaluation_requires_all_samples_and_finite_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            runs = [{'seed': seed, 'scores': {metric: .1 for metric in resume.METRICS}} for seed in resume.SEEDS]
            result = {'epochs': list(resume.EPOCHS), 'seeds': list(resume.SEEDS), 'selected_epoch': 400,
                      'validation': {str(epoch): runs for epoch in resume.EPOCHS}, 'test': runs}
            entry = {'generation': {'returned_records': 112, 'requested': 112, 'empty': 0,
                                    'none_or_missing_leaf': 0}, 'orbit': {'failed': 0}}
            (path / 'results.json').write_text(json.dumps(result))
            (path / 'audit.json').write_text(json.dumps({'runs': [entry] * 15}))
            self.assertFalse(resume.finished_evaluation(path))
            for epoch in resume.EPOCHS:
                for seed in resume.SEEDS:
                    sample = path / f'epoch_{epoch}_seed_{seed}' / f'gen_graphs_epoch_{epoch:07}.pickle.xz'
                    sample.parent.mkdir()
                    sample.touch()
            self.assertTrue(resume.finished_evaluation(path))
            result['test'][0]['scores']['degree'] = float('nan')
            (path / 'results.json').write_text(json.dumps(result))
            self.assertFalse(resume.finished_evaluation(path))

    def test_refuses_active_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / 'train_block/seed_1234'
            run.mkdir(parents=True)
            (run / 'runtime_config.yaml').write_text('run_id: 123\n')
            with patch.object(resume, 'process_alive', return_value=True):
                with self.assertRaisesRegex(ValueError, 'stop the original'):
                    resume.ensure_stopped(Path(tmp))

    def test_reuses_completed_and_restarts_only_unfinished_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            study = root / 'study'
            study.mkdir()
            (study / 'study.json').write_text(json.dumps({'status': 'interrupted',
                'training_seeds': list(resume.SEEDS), 'epochs': list(resume.EPOCHS),
                'generation_seeds': list(resume.SEEDS), 'permutation_seed': 5678}))
            (root / 'configs').mkdir()
            (root / 'reports').mkdir()
            (root / 'scripts').mkdir()
            (root / 'scripts/run_community_block_study.py').write_text('# launcher\n')
            (root / 'CHANGELOG.md').write_text('# Change log\n')
            cfg = {'seed': 1234, 'exp_dir': 'unused', 'dataset': {'name': 'enzyme'}, 'model': {}}
            for arm in ('bfsdc', 'block'):
                (root / f'configs/higen_Enz_confirmatory_{arm if arm == "bfsdc" else "block_5678"}.yaml').write_text(yaml.safe_dump(cfg))
                for seed in resume.SEEDS:
                    run = study / f'train_{arm}' / f'seed_{seed}'
                    run.mkdir(parents=True)
                    (run / 'input.yaml').write_text(yaml.safe_dump(cfg))
                    if (arm, seed) != ('block', 1234):
                        (run / 'complete').touch()
            partial = study / 'train_block/seed_1234/model_partial.pth'
            partial.write_bytes(b'preserve')
            commands = []
            def fake_command(command, log):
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
                    (output / 'audit.json').write_text(json.dumps({'settings': {}, 'split': {}}))
                    result = {'selected_epoch': 400, 'test': [{'scores': {m: .1 for m in resume.METRICS}} for _ in resume.SEEDS]}
                    (output / 'results.json').write_text(json.dumps(result))
            def complete(path):
                return (Path(path) / 'complete').exists()
            def fake_digest(path):
                return 'verified-checkpoint'
            with patch.object(resume, 'ROOT', root), patch.object(resume, 'ensure_stopped'), \
                 patch.object(resume, 'check_inputs'), patch.object(resume, 'completed_training', side_effect=complete), \
                 patch.object(resume, 'finished_evaluation', side_effect=complete), \
                 patch.object(resume, 'run_command', side_effect=fake_command), patch.object(resume, 'sha256', side_effect=fake_digest):
                resume.resume_study(study)
            trains = [x for x in commands if 'train_seeds.py' in x[1]]
            evaluations = [x for x in commands if 'evaluate_checkpoints.py' in x[1]]
            self.assertEqual(len(trains), 1)
            self.assertEqual(trains[0][trains[0].index('--seeds') + 1], '1234')
            self.assertIn('--permutation-seed', trains[0])
            self.assertEqual(len(evaluations), 6)
            self.assertEqual(partial.read_bytes(), b'preserve')
            state = json.loads((study / 'study.json').read_text())
            self.assertEqual(state['status'], 'completed')
            resumed = json.loads(Path(state['resume_state']).read_text())
            self.assertIn('resume_attempts/block_1234_0001', resumed['training']['block_1234'])
            self.assertEqual(resumed['training']['bfsdc_1234'], str((study / 'train_bfsdc/seed_1234').resolve()))


if __name__ == '__main__':
    unittest.main()
