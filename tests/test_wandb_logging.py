import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from utils.wandb_logging import track_run


class TrackingPolicyTests(unittest.TestCase):
    def test_smoke_and_analysis_never_initialize_wandb(self):
        sdk = MagicMock()
        cases = [(kind,{}) for kind in ('evaluation','live_validation','checkpoint_dynamics',
                  'checkpoint_diagnostic','sbm-suite-smoke')]
        cases += [('train',{'smoke_test':True}),('sbm-suite',{'smoke':True})]
        with patch.dict(os.environ,{'WANDB_MODE':'online'},clear=True), patch.dict('sys.modules',{'wandb':sdk}):
            for kind,metadata in cases:
                with self.subTest(kind=kind,metadata=metadata):
                    with track_run(kind,'.',metadata) as run:
                        self.assertIsNone(run)
            with track_run('train','.',{},name='test-smoke') as run:
                self.assertIsNone(run)
        sdk.init.assert_not_called()

    def test_real_training_remains_tracked(self):
        sdk = MagicMock()
        expected = sdk.init.return_value.__enter__.return_value
        with tempfile.TemporaryDirectory() as output:
            with patch.dict(os.environ,{'WANDB_MODE':'online'},clear=True), patch.dict('sys.modules',{'wandb':sdk}):
                for kind in ('train','sbm-suite'):
                    with track_run(kind,output,{'smoke_test':False},step_metric='optimizer_step') as run:
                        self.assertIs(run,expected)
        self.assertEqual(sdk.init.call_count,2)
        expected.define_metric.assert_any_call('*',step_metric='optimizer_step')

    def test_smoke_name_from_environment_is_blocked(self):
        sdk = MagicMock()
        with patch.dict(os.environ,{'WANDB_MODE':'online','WANDB_NAME':'SBM-smoke'},clear=True), patch.dict('sys.modules',{'wandb':sdk}):
            with track_run('train','.',{}) as run:
                self.assertIsNone(run)
        sdk.init.assert_not_called()


if __name__ == '__main__':
    unittest.main()
