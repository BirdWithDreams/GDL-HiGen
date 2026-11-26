"""Restoration/observational tests. Existing weights are never updated."""
import copy
import importlib.util
from pathlib import Path
import sys
import unittest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import diagnose as d
import torch


class DiagnosticTests(unittest.TestCase):
    def test_nonfinite_output_is_explicit(self):
        x=torch.tensor([float('nan'),float('inf'),-float('inf'),2.])
        self.assertEqual(d.safe(x),['NaN','Infinity','-Infinity',2.])
        self.assertEqual(d.stats(x)['nan'],1)

    def test_shadow_masks_and_degenerate_zero_count(self):
        z=torch.tensor([[[-1000.,-1001.,0.]],[[2.,1.,0.]]])
        mask=torch.tensor([[1.,1.,0.],[0.,0.,0.]])
        y=torch.tensor([[1.,0.,0.],[0.,0.,0.]]);n=torch.tensor([1.,0.])
        nll,_=d.shadow_multinomial(z,y,n,mask)
        self.assertAlmostEqual(float(nll[0,0]),.3132616875,places=8)
        self.assertEqual(float(nll[1,0]),0.)

    def test_original_padding_sensitivity_and_shadow_invariance(self):
        y=torch.tensor([[1.,0.]]);n=torch.tensor([1.]);z=torch.tensor([[[-1000.,-1001.]]])
        padded=torch.cat([z,torch.zeros(1,1,1)],dim=2);yp=torch.tensor([[1.,0.,0.]])
        legacy=d.mh.get_nll_multinomial(z.clone(),y,n,'none',torch.ones(1,2))
        legacy_padded=d.mh.get_nll_multinomial(padded.clone(),yp,n,'none',torch.tensor([[1.,1.,0.]]))
        a,_=d.shadow_multinomial(z,y,n,torch.ones(1,2))
        b,_=d.shadow_multinomial(padded,yp,n,torch.tensor([[1.,1.,0.]]))
        self.assertGreater(float(legacy_padded-legacy),900.)
        self.assertAlmostEqual(float(a),float(b),places=12)

    def test_bn_counterfactual_no_buffer_updates_dropout_off_and_restore(self):
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__();self.bn=torch.nn.BatchNorm1d(3);self.dropout=torch.nn.Dropout(.9)
            def forward(self,x):return self.dropout(self.bn(x))
        m=Tiny();x=torch.tensor([[1.,2.,3.],[4.,5.,6.]])
        state=d.fingerprint(m.state_dict());rng=d.fingerprint(d.rng_state());original=d.mh.get_nll_binomial
        versions=[p._version for p in m.parameters()]
        with d.Observe(m,'batch_all',0,[1,2]) as observer:
            a=m(x);b=m(x)
            self.assertTrue(torch.equal(a,b));self.assertFalse(m.dropout.training)
            self.assertEqual(int(m.bn.num_batches_tracked),0)
        self.assertEqual(state,d.fingerprint(m.state_dict()));self.assertTrue(m.training)
        self.assertEqual(rng,d.fingerprint(d.rng_state()));self.assertIs(d.mh.get_nll_binomial,original)
        self.assertEqual(versions,[p._version for p in m.parameters()])

    def test_restoration_on_exception_and_existing_gradient_recorder(self):
        m=torch.nn.Linear(2,1);state=d.fingerprint(m.state_dict());rng=d.fingerprint(d.rng_state())
        old=d.mh.get_nll_multinomial
        with self.assertRaisesRegex(RuntimeError,'fixture'):
            with d.Observe(m,'eval',0,[1]):
                torch.rand(3);raise RuntimeError('fixture')
        self.assertEqual(state,d.fingerprint(m.state_dict()));self.assertEqual(rng,d.fingerprint(d.rng_state()))
        self.assertIs(d.mh.get_nll_multinomial,old)
        self.assertEqual(d.module_gradient_norms(m)['status'],'unavailable_forward_only_no_backward')
        m.weight.grad=torch.ones_like(m.weight)
        self.assertEqual(d.module_gradient_norms(m)['status'],'available_existing_gradients')

    def test_existing_checkpoint_hook_parity_and_bank_identity(self):
        torch.set_num_threads(1)
        run=d.ROOT/'exp/protocol-engineering/ws0-width64-smoke100'
        c,bank,metadata=d.build_bank(run);model=d.mh.Graph_Gen_MultiLevels(c)
        model.load_state_dict(d.trusted_load(run/'checkpoints/step_00000025.pt')['model'])
        one=bank[:1];meta=copy.deepcopy(metadata);meta['batch_numeric_fingerprints']=metadata['batch_numeric_fingerprints'][:1]
        meta['batch_source_ids']=metadata['batch_source_ids'][:1];meta['bank_fingerprint']=d.fingerprint(one)
        state=d.fingerprint(model.state_dict())
        modes={name:module.training for name,module in model.named_modules()}
        a=d.run_pass(model,one,meta,'eval',instrument=False)
        b=d.run_pass(model,one,meta,'eval')
        self.assertEqual(a['validation_loss'],b['validation_loss'])
        self.assertEqual(state,d.fingerprint(model.state_dict()))
        for row in b['batches'][0]['loss_components']:
            self.assertLess(abs(row['normalized_decomposition_error']),1e-5)
        c=d.run_pass(model,one,meta,'batch_all')
        self.assertEqual(state,d.fingerprint(model.state_dict()))
        self.assertEqual(b['start_rng_sha256'],c['start_rng_sha256'])
        self.assertEqual(modes,{name:module.training for name,module in model.named_modules()})


if __name__=='__main__':unittest.main(verbosity=2)
