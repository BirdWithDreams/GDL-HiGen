"""Root-constructor unit tests only: no model, decoder or graph generation."""
import unittest
import torch
from scripts.main_generation_compat_v1 import root_type_adapter,ERROR


class RootTypeTests(unittest.TestCase):
    def test_real_constructor_int_tensor_equivalence_and_rng(self):
        from utils.graph_helper import HG
        old=HG.__dict__['make_root_graph'];rng=torch.get_rng_state().clone()
        reference=HG.make_root_graph(num_leafnodes=30,sum_leafedges=torch.tensor(60),n_levels=2,hg_name='HG0',num_leafedges=120)
        with self.assertRaises(AttributeError) as exc:HG.make_root_graph(num_leafnodes=30,sum_leafedges=60,n_levels=2,hg_name='HG0',num_leafedges=120)
        self.assertEqual(repr(exc.exception),ERROR)
        with root_type_adapter():
            actual=HG.make_root_graph(num_leafnodes=30,sum_leafedges=60,n_levels=2,hg_name='HG0',num_leafedges=120)
            for key in reference.keys():
                a,b=reference[key],actual[key]
                if torch.is_tensor(a):self.assertTrue(torch.equal(a,b));self.assertEqual(a.dtype,b.dtype)
                else:self.assertEqual(a,b)
            positional=HG.make_root_graph(30,60,2,'HG0',num_leafedges=120)
            self.assertTrue(torch.equal(reference.sum_leafedges,positional.sum_leafedges))
        self.assertIs(HG.__dict__['make_root_graph'],old);self.assertTrue(torch.equal(rng,torch.get_rng_state()))

    def test_exception_restores_original(self):
        from utils.graph_helper import HG
        old=HG.__dict__['make_root_graph']
        with self.assertRaises(RuntimeError):
            with root_type_adapter():raise RuntimeError('test')
        self.assertIs(HG.__dict__['make_root_graph'],old)


if __name__=='__main__':unittest.main(verbosity=2)
