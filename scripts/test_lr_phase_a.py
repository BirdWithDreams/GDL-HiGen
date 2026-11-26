"""Small schedule/configuration/CLI checks only. No model or graph generation."""
import copy
import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from scripts import lr_pilot_phase_a as p
from scripts import compare_lr_phase_a as comparison


class PhaseATests(unittest.TestCase):
    def scheduler(self,candidate):
        settings={'name':'constant','horizon_updates':30000} if candidate=='A' else {'name':'warmup_cosine','warmup_updates':250,'min_lr_ratio':.1,'horizon_updates':30000}
        optimizer=torch.optim.Adam([torch.nn.Parameter(torch.zeros(()))],lr=.0005)
        return p.HorizonSchedule(optimizer,settings,5000)

    def test_schedule_values_and_separate_horizon(self):
        import math
        a,b=self.scheduler('A'),self.scheduler('B')
        for step in [1,250,1000,2500,5000,30000]:self.assertEqual(a.apply(step),.0005)
        self.assertAlmostEqual(b.apply(1),.0005/250)
        self.assertEqual(b.apply(250),.0005)
        self.assertAlmostEqual(b.apply(30000),.00005)
        expected=.00005+(.0005-.00005)*.5*(1+math.cos(math.pi*(5000-250)/(30000-250)))
        self.assertAlmostEqual(b.apply(5000),expected);self.assertGreater(b.apply(5000),.00045)
        self.assertEqual(b.stage_budget,5000);self.assertEqual(b.total,30000)

    def test_scheduler_resume_and_reject_changed_contract(self):
        first=self.scheduler('B');first.apply(1733);state=copy.deepcopy(first.state_dict())
        second=self.scheduler('B');second.load_state_dict(state)
        self.assertEqual(second.completed,1733)
        for step in [1734,2500,5000]:self.assertEqual(first.apply(step),second.apply(step))
        state['stage_budget']=30000
        with self.assertRaises(ValueError):second.load_state_dict(state)

    def test_scope_restores_engine_even_on_error(self):
        original=p.t.UpdateSchedule
        with self.assertRaises(RuntimeError):
            with p.horizon_engine():
                self.assertIs(p.t.UpdateSchedule,p.HorizonSchedule);raise RuntimeError('fixture')
        self.assertIs(p.t.UpdateSchedule,original)

    def test_resolved_contracts_and_no_model_construction(self):
        with patch.object(p.t,'construct_model',side_effect=AssertionError('Model forbidden')):
            contexts=[p.resolve(f'configs/protocol/lr_phase_a_ws0_{c}.yaml') for c in ['a','b']]
            self.assertTrue(p.compare_contracts(contexts))
            for c in contexts:
                s=c['protocol']['training'];self.assertEqual(s['max_updates'],5000);self.assertFalse(s['early_stopping'])
                self.assertEqual(s['checkpoint_steps'],[1000,2500,5000]);self.assertEqual(s['validation_every_updates'],250)
                self.assertIsNone(s['gradient_clip_norm']);self.assertEqual(len(c['identity']['calibration']['source_ids']),84)

    def test_generation_contract_rejects_bad_arguments_before_loading(self):
        for step,count,seed in [(6000,60,601101),(1000,3,601101),(1000,60,1)]:
            with self.assertRaises(ValueError):p.generate({},Path('/nonexistent'),step,count,seed)

    def test_comparison_handles_missing_runs_without_inventing_results(self):
        with tempfile.TemporaryDirectory() as d:
            r=comparison.read_run(d);self.assertEqual(r['status'],'not_started');self.assertEqual(r['structural'],[])

    def test_comparison_reads_fixture_and_validation_routing(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'history.csv').write_text('optimizer_step,train_loss,validation_loss,learning_rate,gradient_norm_pre_clip\n1000,0.8,1.1,0.0005,2.0\n')
            r=comparison.read_run(root);self.assertEqual(r['optimizer_steps'],1000);self.assertFalse(r['structural'][0]['evaluation_exists'])
            dest=root/'generation-step-00001000/validation-evaluation';dest.mkdir(parents=True)
            (dest/'metrics.json').write_text(json.dumps({'stage':'final','reference_split':'test','metrics':{}}))
            with self.assertRaises(ValueError):comparison.read_run(root)


if __name__=='__main__':unittest.main(verbosity=2)
