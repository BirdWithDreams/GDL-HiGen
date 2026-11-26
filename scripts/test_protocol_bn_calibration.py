"""Training-only BN selection, freezing and RNG tests (no optimizer updates)."""
import copy
import unittest
import torch
from scripts import protocol_training as t
from scripts.protocol_bn_calibration import calibrated_copy,select_parent_gps
from scripts.test_protocol_infrastructure import TinyData,equal_state
from scripts.protocol_calibrated import resolve


class BankModel(torch.nn.Module):
    def __init__(self):
        super().__init__();self.gnn_parent_mdl=torch.nn.Module();self.gnn_parent_mdl.GNN_model=torch.nn.Module()
        self.gnn_parent_mdl.GNN_model.layers=torch.nn.Sequential(torch.nn.BatchNorm1d(3),torch.nn.Linear(3,3))
        self.other=torch.nn.BatchNorm1d(3);self.dropout=torch.nn.Dropout(.7)
    def forward(self,x):
        if self.dropout.training:raise RuntimeError('Dropout incorrectly enabled')
        return self.other(self.dropout(self.gnn_parent_mdl.GNN_model.layers(x))).square().mean()


class CalibrationTests(unittest.TestCase):
    def test_training_only_buffer_scope_determinism_rng_and_eval(self):
        torch.set_num_threads(1);t.seed_all(23);model=BankModel();model.train()
        train=TinyData(8);before=copy.deepcopy(model.state_dict());rng=t.rng_state(train)
        clone,meta=calibrated_copy(model,train,2);again,meta2=calibrated_copy(model,train,2)
        self.assertTrue(equal_state(before,model.state_dict()));self.assertTrue(equal_state(rng,t.rng_state(train)))
        self.assertTrue(model.training);self.assertTrue(model.dropout.training)
        self.assertTrue(equal_state(clone.state_dict(),again.state_dict()));self.assertEqual(meta,meta2)
        self.assertEqual(meta['training_graph_count'],8);self.assertEqual(meta['batches'],4)
        self.assertTrue(all(not m.training for m in clone.modules()))
        for n,m in clone.named_modules():
            if select_parent_gps(n,m):self.assertEqual(m.num_batches_tracked,4)
        self.assertTrue(equal_state(clone.other.state_dict(),model.other.state_dict()))
        for (n,p),(n2,q) in zip(model.named_parameters(),clone.named_parameters()):self.assertTrue(torch.equal(p,q))
        state=copy.deepcopy(clone.state_dict());value=t.validate_loss(clone,TinyData(2),2,9000001)
        self.assertTrue(torch.isfinite(torch.tensor(value)));self.assertTrue(equal_state(state,clone.state_dict()))

    def test_exception_restores_rng_and_original_model(self):
        class Broken(TinyData):
            def __getitem__(self,i):
                if i==2:raise RuntimeError('fixture failure')
                return super().__getitem__(i)
        model=BankModel();bank=Broken(8);before=copy.deepcopy(model.state_dict());rng=t.rng_state(bank)
        with self.assertRaises(RuntimeError):calibrated_copy(model,bank,2)
        self.assertTrue(equal_state(before,model.state_dict()));self.assertTrue(equal_state(rng,t.rng_state(bank)))

    def test_training_only_identity_and_validation_test_isolation(self):
        a=resolve('configs/protocol/width64_ws0_stable_calibrated_v2.yaml')
        fit=set(a['identity']['calibration']['source_ids']);dev=set(a['cache']['split_source_ids']['dev']);test=set(a['cache']['split_source_ids']['test'])
        self.assertEqual(len(fit),84);self.assertFalse(fit&dev);self.assertFalse(fit&test)
        self.assertEqual(a['identity']['calibration']['passes'],1)
        self.assertEqual(a['resolved']['gt']['attn_dropout'],.5)


if __name__=='__main__':unittest.main(verbosity=2)
