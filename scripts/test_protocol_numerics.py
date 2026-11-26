"""Bounded mathematical/restoration tests for explicit corrected likelihood."""
import copy
from decimal import Decimal,localcontext
import math
import tempfile
from pathlib import Path
import unittest
import torch
from scripts.protocol_numerics import masked_multinomial as nll,numerical_protocol
from scripts.test_protocol_infrastructure import TinyData,TinyModel,equal_state
from scripts import protocol_training as t


class NumericsTests(unittest.TestCase):
    def test_analytic_value_gradient_padding_and_no_mutation(self):
        z=torch.tensor([[[-1000.,-1001.,1e9]]],dtype=torch.double,requires_grad=True)
        before=z.detach().clone();y=torch.tensor([[2.,1.,0.]],dtype=torch.double);N=torch.tensor([3.],dtype=torch.double);mask=torch.tensor([[1,1,0]])
        value=nll(z,y,N,'none',mask)
        expected=3*math.log1p(math.exp(-1))+1-math.log(3)
        self.assertAlmostEqual(value.item(),expected,places=12);value.sum().backward()
        grad=3*torch.softmax(z.detach()[0,0,:2],0)-y[0,:2]
        torch.testing.assert_close(z.grad[0,0,:2],grad);self.assertEqual(z.grad[0,0,2],0)
        self.assertTrue(torch.equal(z.detach(),before))
        for pad in [float('nan'),float('inf'),float('-inf'),-1e30]:
            b=before.clone();b[0,0,2]=pad
            torch.testing.assert_close(nll(b,y,N,'none',mask),value.detach(),rtol=0,atol=0)

    def test_high_precision(self):
        with localcontext() as c:
            c.prec=70
            z=[Decimal('-1000.3'),Decimal('-1002.7'),Decimal('-999.1')];y=[2,0,3];N=5
            lse=max(z)+(sum((v-max(z)).exp() for v in z)).ln()
            expected=N*lse-sum(Decimal(v)*w for v,w in zip(y,z))-Decimal(math.factorial(N)//math.prod(math.factorial(v) for v in y)).ln()
        actual=nll(torch.tensor([[[float(v) for v in z]]],dtype=torch.double),torch.tensor([y],dtype=torch.double),torch.tensor([N],dtype=torch.double),'none',torch.ones(1,3))
        self.assertAlmostEqual(actual.item(),float(expected),places=11)

    def test_gradcheck_and_reductions(self):
        z=torch.randn(2,2,3,dtype=torch.double,requires_grad=True);y=torch.tensor([[2.,1.,0.],[0.,1.,1.]],dtype=torch.double);N=y.sum(1);mask=torch.tensor([[1,1,0],[1,1,1]])
        for mode in ['logit','logitsigm']:
            self.assertTrue(torch.autograd.gradcheck(lambda x:nll(x,y,N,'none',mask,mode),z))
            out=nll(z,y,N,'none',mask,mode)
            torch.testing.assert_close(nll(z,y,N,'sum',mask,mode),out.sum(0));torch.testing.assert_close(nll(z,y,N,'mean',mask,mode),out.mean(0))

    def test_empty_and_impossible_support(self):
        z=torch.tensor([[[float('-inf'),0.]]],requires_grad=True);y=torch.zeros(1,2);N=torch.zeros(1);mask=torch.zeros(1,2)
        out=nll(z,y,N,'none',mask);self.assertEqual(out.item(),0);out.sum().backward();self.assertTrue(torch.isfinite(z.grad).all())
        y[0,0]=1;N[0]=1
        self.assertTrue(torch.isposinf(nll(z,y,N,'none',mask)).all())
        mask[0,0]=1;self.assertTrue(torch.isposinf(nll(z,y,N,'none',mask)).all())
        with self.assertRaises(FloatingPointError),numerical_protocol():
            import model_higen as m
            m.get_nll_multinomial(z,y,N,'none',mask)

    def test_invalid_inputs_and_exception_restoration(self):
        import model_higen as m
        old=m.get_nll_multinomial;oldnan=torch.nan_to_num
        with self.assertRaises(FloatingPointError),numerical_protocol():
            m.get_nll_multinomial(torch.full((1,1,2),float('nan')),torch.ones(1,2),torch.tensor([2.]),'none',torch.ones(1,2))
        self.assertIs(m.get_nll_multinomial,old);self.assertIs(torch.nan_to_num,oldnan)
        with self.assertRaises(ValueError):nll(torch.zeros(1,1,2),torch.ones(1,2),torch.ones(1),'none',torch.ones(1,2))

    def test_strict_pre_sanitization_failure(self):
        # Call from a frame matching the original model loss-normalizer boundary.
        scope={'__name__':'model_higen','torch':torch}
        exec('def get_nll_avg_level():\n return torch.nan_to_num(torch.tensor(float("inf")))',scope)
        with self.assertRaises(FloatingPointError),numerical_protocol():scope['get_nll_avg_level']()

    def test_exact_resume_and_ordinary_eval_restoration(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as d,numerical_protocol():
            settings=dict(max_updates=3,batch_size=2,seed=2,validation_every_updates=1,checkpoint_every_updates=1,checkpoint_steps=[1,2,3])
            t.seed_all(12);a=TinyModel();start=copy.deepcopy(a.state_dict())
            t.train_fixed(a,TinyData(),TinyData(2),settings,Path(d)/'a',{'test':'v2'})
            b=TinyModel();b.load_state_dict(start)
            t.train_fixed(b,TinyData(),TinyData(2),settings,Path(d)/'b',{'test':'v2'},interrupt_after=1)
            t.train_fixed(b,TinyData(),TinyData(2),settings,Path(d)/'b',{'test':'v2'},resume=True)
            x=t.trusted_load(Path(d)/'a/checkpoints/final.pt');y=t.trusted_load(Path(d)/'b/checkpoints/final.pt')
            for key in ['model','optimizer','rng','sampler','scheduler']:self.assertTrue(equal_state(x[key],y[key]),key)
            self.assertEqual(x['optimizer_step'],3)
            for step in [1,2,3]:self.assertTrue((Path(d)/f'b/checkpoints/step_{step:08d}.pt').exists())


if __name__=='__main__':unittest.main(verbosity=2)
