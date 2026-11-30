import unittest
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

from experiments.augmentation import analyze
from experiments.augmentation.analyze import summarize
from experiments.augmentation.run_study import KINDS, METRICS, ORDER_SEEDS, TRAIN_SEEDS, digest


class SummaryTest(unittest.TestCase):
    def test_paired_model_and_graph_differences(self):
        rows = {}
        for arm, offset in [('control', 0.0), ('augmented', 1.0)]:
            rows[arm] = {}
            for index, seed in enumerate(TRAIN_SEEDS):
                clean = {'a': 10.0 + index + offset, 'b': 20.0 + index + offset}
                conditional = {'clean': clean}
                for kind in KINDS:
                    for ordering in ORDER_SEEDS:
                        conditional[f'{kind}_{ordering}'] = {'a': clean['a'] + 2, 'b': clean['b'] - 2}
                rows[arm][str(seed)] = {'mmd_mean': {m: index + offset for m in METRICS},
                                        'mmd_generation_sd': {m: .25 for m in METRICS},
                                        'conditional': conditional}
        result = summarize(rows)
        for metric in METRICS:
            self.assertEqual(result['mmd'][metric]['paired_aug_minus_control']['mean'], 1.0)
            self.assertEqual(result['mmd'][metric]['control']['model_sd'], 1.0)
            self.assertEqual(result['mmd'][metric]['control']['mean_generation_sd'], .25)
        for kind in KINDS:
            group = result['conditional'][kind]
            self.assertEqual(group['control']['signed_delta'], 0.0)
            self.assertEqual(group['control']['absolute_graph_delta'], 2.0)
            self.assertEqual(group['paired_aug_minus_control']['mean'], 1.0)
        self.assertEqual(result['conditional']['clean']['control']['absolute_graph_delta'], 0.0)

    def test_report_from_complete_fixture(self):
        rows = {}
        for arm, offset in [('control', 0.0), ('augmented', 1.0)]:
            rows[arm] = {}
            for index, seed in enumerate(TRAIN_SEEDS):
                clean = {'g': 5.0 + index + offset}
                conditional = {'clean': clean, **{f'{kind}_{ordering}': {'g': clean['g'] + 1}
                               for kind in KINDS for ordering in ORDER_SEEDS}}
                rows[arm][str(seed)] = {'mmd_mean': {m: float(index) + offset for m in METRICS},
                                        'mmd_generation_sd': {m: 0.5 for m in METRICS},
                                        'conditional': conditional}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'inputs.json').write_text('{}')
            output, report = root / 'summary.json', root / 'report.md'
            args = ['analyze', '--study', str(root), '--output', str(output), '--report', str(report)]
            with patch.object(analyze, 'collect', return_value=rows), patch('sys.argv', args):
                analyze.main()
            self.assertEqual(json.loads(output.read_text())['summary']['mmd']['degree']['paired_aug_minus_control']['mean'], 1.0)
            self.assertIn('not graph NLL', report.read_text())

    def test_collects_all_cells_and_rejects_missing_condition(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'source'
            source.mkdir()
            (source / 'split_manifest.json').write_text(json.dumps({'splits': {'test': ['g']}}))
            study, inputs = root / 'study', root / 'inputs'
            study.mkdir()
            frozen = {'input_path': str(inputs), 'source': {}}
            (study / 'inputs.json').write_text(json.dumps(frozen))
            names = ['clean'] + [f'{kind}_{seed}' for kind in KINDS for seed in ORDER_SEEDS]
            for arm in ('control', 'augmented'):
                for seed in TRAIN_SEEDS:
                    cell = study / arm / f'seed_{seed}'
                    run, evaluation = cell / 'run', cell / 'eval'
                    run.mkdir(parents=True)
                    evaluation.mkdir()
                    (run / 'input.yaml').write_text('fixture')
                    (evaluation / 'audit.json').write_text(json.dumps({'settings': {}, 'split': {}}))
                    scores = {m: .1 for m in METRICS}
                    (evaluation / 'results.json').write_text(json.dumps({'selected_epoch': 400,
                        'test': [{'scores': scores} for _ in range(3)]}))
                    cond = {}
                    for name in names:
                        path = cell / f'{name}.json'
                        path.write_text(json.dumps({'config_sha256': digest(run / 'input.yaml'), 'split': {},
                            'graphs': [{'graph_id': 'g', 'conditional_loss_sum': 1.0}]}))
                        cond[name] = {'path': str(path), 'sha256': digest(path)}
                    (cell / 'completed.json').write_text(json.dumps({'training': str(run),
                        'evaluation': str(evaluation), 'conditional': cond}))
            with patch.object(analyze, 'SOURCE', source), patch.object(analyze, 'freeze', return_value=frozen), \
                    patch.object(analyze, 'verify_source_archive'), patch.object(analyze, 'valid_training', return_value=True), \
                    patch.object(analyze, 'checkpoint_hashes', return_value={}), \
                    patch.object(analyze, 'verified_evaluation', return_value=True), \
                    patch.object(analyze, 'valid_conditional', return_value=True):
                rows = analyze.collect(study)
                self.assertEqual(sum(len(v) for v in rows.values()), 6)
                self.assertEqual(len(rows['control']['1234']['conditional']), 13)
                receipt = study / 'control/seed_1234/completed.json'
                data = json.loads(receipt.read_text())
                del data['conditional']['global_7678']
                receipt.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    analyze.collect(study)


if __name__ == '__main__':
    unittest.main()
