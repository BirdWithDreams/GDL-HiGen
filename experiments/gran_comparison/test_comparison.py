"""Focused checks for seed pairing and model-level restart."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.gran_comparison.analyze import summarize
from experiments.gran_comparison.inputs import METRICS, ORDERS, TRAIN_SEEDS, write_json
from experiments.gran_comparison import run_study


class ComparisonTests(unittest.TestCase):
    def test_archived_bfsdc_never_launches_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'pair'
            archive = {'training': str(Path(temporary) / 'archived_training'), 'checkpoints': {}}

            def stage(cmd, log, lock):
                self.assertEqual(cmd[3], 'evaluate')
                self.assertEqual(Path(cmd[cmd.index('--archive') + 1]), output / 'archived_input.json')
                destination = Path(cmd[cmd.index('--path') + 1])
                destination.mkdir()
                write_json(destination / 'audit.json', {'status': 'completed'})
                write_json(destination / 'results.json', {})

            with patch.object(run_study, 'run_stage', side_effect=stage) as worker, \
                 patch.object(run_study, 'verify_training') as verify_training, \
                 patch.object(run_study, 'verify_evaluation', return_value=({}, {})):
                run_study.run_pair(output, Path('/bfsdc'), 'higen', 1234, False, None, archive)
                run_study.run_pair(output, Path('/bfsdc'), 'higen', 1234, False, None, archive)
            self.assertEqual(worker.call_count, 1)
            verify_training.assert_not_called()
            self.assertFalse(list(output.glob('train_*')))

    def test_absolute_shift_distinguishes_sensitivity_from_degradation(self):
        cells = {model: {order: {} for order in ORDERS} for model in run_study.MODELS}
        for order in ORDERS:
            for seed in TRAIN_SEEDS:
                shifts = dict(zip(METRICS, (0.01, -0.03, 0.01, -0.01))) if order != 'bfsdc' else dict.fromkeys(METRICS, 0)
                for model, values in (('higen', shifts), ('gran', dict.fromkeys(METRICS, 0.01 if order != 'bfsdc' else 0))):
                    cells[model][order][seed] = {'test_mean': {m: .1 + x for m, x in values.items()}}
        report = summarize(cells)
        self.assertEqual(report['finding'], 'mixed across metrics')
        self.assertEqual(report['metrics']['clustering']['finding'], 'supports lower GRAN sensitivity')
        self.assertAlmostEqual(report['metrics']['clustering']['mean_difference_in_absolute_change'], .02)
        self.assertAlmostEqual(report['metrics']['clustering']['models']['higen']['mean_signed_change'], -.03)
        self.assertEqual(report['metrics']['spectral']['finding'], 'inconclusive')

    def test_retry_skips_finished_training_and_keeps_partial_attempt(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'pair'
            partial = output / 'train_0001'
            partial.mkdir(parents=True)
            (partial / 'partial.pth').write_text('preserved')
            attempted = []

            def stage(cmd, log, lock):
                phase = cmd[3]
                destination = Path(cmd[cmd.index('--path') + 1])
                attempted.append((phase, destination.name))
                destination.mkdir()
                if phase == 'train':
                    write_json(destination / 'training.json', {})
                elif destination.name == 'eval_0001':
                    write_json(destination / 'audit.json', {'status': 'failed'})
                    raise KeyboardInterrupt
                else:
                    write_json(destination / 'audit.json', {'status': 'completed'})
                    write_json(destination / 'results.json', {})

            with patch.object(run_study, 'run_stage', side_effect=stage), \
                 patch.object(run_study, 'verify_training', return_value={'checkpoints': {}}), \
                 patch.object(run_study, 'verify_evaluation', return_value=({}, {})):
                with self.assertRaises(KeyboardInterrupt):
                    run_study.run_pair(output, Path('/arm'), 'gran', 1234, True, None)
                run_study.run_pair(output, Path('/arm'), 'gran', 1234, True, None)
                run_study.run_pair(output, Path('/arm'), 'gran', 1234, True, None)
            self.assertEqual(attempted, [('train', 'train_0002'), ('evaluate', 'eval_0001'),
                                         ('evaluate', 'eval_0002')])
            self.assertEqual((partial / 'partial.pth').read_text(), 'preserved')
            self.assertTrue((output / 'completed.json').is_file())


if __name__ == '__main__':
    unittest.main()
