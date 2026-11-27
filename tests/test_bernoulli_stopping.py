"""Characterize the existing Bernoulli leaf stopping rule on controlled rows."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from utils.graph_helper import Data2
from model_higen import Edge_Link_Prediction


class BernoulliStoppingTests(unittest.TestCase):
    def sample(self, budget, row):
        n = len(row) + 1
        edge_index = (torch.tensor([[0, 1], [1, 0]]) if n > 2
                      else torch.empty((2, 0), dtype=torch.long))
        existing = torch.ones(edge_index.shape[1])
        part = Data2(num_nodes=n, is_completed=False, all_weight=torch.tensor(float(budget)),
                     edge_index_orig=edge_index, edge_weight_orig=existing,
                     edge_index_aug=torch.tensor([[n-1] * (n-1), list(range(n-1))]))
        batch = SimpleNamespace(x=torch.zeros(n, 1), edge_index_aug=part.edge_index_aug,
                                edge_index_aug_batch=torch.zeros(n-1, dtype=torch.long),
                                num_aug_edges=torch.tensor([n-1]))
        predictor = SimpleNamespace(
            node2edge_attr=lambda *a, **k: None,
            get_aug_part_attributes=lambda **k: (None, None, None, None, None, None),
            dist='mix_Bernouli', model_theta=lambda *a: torch.zeros(n-1, 1, 1),
            model_alpha=lambda *a: torch.zeros(n-1, 1), num_mix_component=1,
            gen_completion_part='NumEdges', no_self_edge=True,
        )
        with patch('model_higen.Batch.to_data_list', return_value=[part]), \
             patch('model_higen.get_reduced_attr', return_value=torch.zeros(1, 1)), \
             patch('torch.bernoulli', return_value=torch.tensor(row, dtype=torch.float)):
            return Edge_Link_Prediction.get_loss_gen_part(predictor, batch, None, to_gen=True)[0]

    def test_equality_does_not_stop(self):
        result = self.sample(1, [0., 0.])
        self.assertFalse(result.is_completed)
        self.assertEqual(torch.tril(result.adj(True)).sum().item(), 1)

    def test_overshoot_retains_the_entire_row(self):
        result = self.sample(1, [1., 1.])
        self.assertTrue(result.is_completed)
        self.assertEqual(torch.tril(result.adj(True)).sum().item(), 3)

    def test_zero_budget_with_zero_row_does_not_stop(self):
        result = self.sample(0, [0.])
        self.assertFalse(result.is_completed)
        self.assertEqual(torch.tril(result.adj(True)).sum().item(), 0)


if __name__ == '__main__':
    unittest.main()
