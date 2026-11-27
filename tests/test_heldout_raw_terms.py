import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from heldout_raw_terms import capture_raw_terms
from utils.loss import get_mixture_nll, get_nll_multinomial


class Predictor:
    def get_nll_avg_level(self, nll, batch, part_bipart, post_mixture=False):
        return nll.mean()


class RawTermTests(unittest.TestCase):
    def test_capture_checks_finiteness_and_restores_method(self):
        predictor = Predictor()
        model = SimpleNamespace(graph_gen_levels=[SimpleNamespace(link_pred_part=predictor)])
        batch = SimpleNamespace(label=torch.tensor([1.]), num_aug_edges=torch.tensor([1]),
                                part_id=torch.tensor([0]), num_nodes_aug_graph=torch.tensor([2]))
        with capture_raw_terms(model) as records:
            self.assertEqual(predictor.get_nll_avg_level(torch.tensor([0.]), batch, 'part').item(), 0.)
            self.assertEqual(records[0]['raw_nll'], [0.])
            with self.assertRaisesRegex(ValueError, 'Non-finite pre-normalization'):
                predictor.get_nll_avg_level(torch.tensor([float('nan')]), batch, 'part')
        self.assertEqual(predictor.get_nll_avg_level.__func__, Predictor.get_nll_avg_level)

    def test_mixture_and_multinomial_match_hand_computation(self):
        nll = get_mixture_nll(torch.tensor([[-math.log(.2), -math.log(.6)]]),
                              torch.tensor([[0., 0.]]), None, None, alpha_level='graph')
        self.assertAlmostEqual(nll.item(), -math.log(.4), places=6)
        result = get_nll_multinomial(torch.tensor([[[0., 0.]]]), torch.tensor([[1., 1.]]),
                                     torch.tensor([2.]), reduction='none', mask=torch.ones(1, 2))
        self.assertAlmostEqual(result.item(), -math.log(.5), places=5)


class ConditionalAggregationTests(unittest.TestCase):
    def test_zero_contributions_and_joint_bipartite_convention(self):
        from evaluate_conditional_loss import totals
        result = totals([{'level':0,'component':'part','raw_nll':[0.,2.]},
                         {'level':1,'component':'bipart','raw_nll':[6.]}])
        self.assertEqual(result, {'0:part':2.,'1:bipart':3.})

    def test_probability_guard_restores_after_failure(self):
        import model_higen
        from heldout_raw_terms import check_probability_terms
        original = model_higen.get_mixture_nll
        with self.assertRaisesRegex(ValueError, 'Non-finite'):
            with check_probability_terms():
                model_higen.get_mixture_nll(torch.tensor([[float('nan')]]),
                                            torch.zeros(1,1),None,None)
        self.assertIs(model_higen.get_mixture_nll, original)
