import unittest
from types import SimpleNamespace

import torch
from utils.graph_helper import Data2
from scripts.trace_generation_budgets import trace_level


class TraceTests(unittest.TestCase):
    def test_wrapper_records_sampled_weight_and_returns_original_result(self):
        before = Data2(part_id=0, all_weight=torch.tensor(2.), remaining_weight=torch.tensor(1.),
                       num_nodes=2, edge_index_orig=torch.tensor([[0], [0]]),
                       edge_weight_orig=torch.tensor([1.]))
        after = Data2(part_id=0, is_completed=True, num_nodes=2,
                      edge_index=torch.tensor([[0, 1, 1], [0, 0, 1]]),
                      edge_weight=torch.tensor([1., 1., 1.]),
                      remaining_weight=torch.tensor(0.))
        output = [after]
        predictor = SimpleNamespace(get_loss_gen_part=lambda batch, **kwargs: output)
        level = SimpleNamespace(link_pred_part=predictor)
        records = []
        trace_level(level, records)
        batch = SimpleNamespace(to_data_list=lambda: [before])
        self.assertIs(predictor.get_loss_gen_part(batch, to_gen=True), output)
        self.assertEqual(records[0]['weight_before'], 1.)
        self.assertEqual(records[0]['weight_after'], 3.)
        self.assertEqual(records[0]['sampled_row_weight'], 2.)
        self.assertTrue(records[0]['completed'])


if __name__ == '__main__':
    unittest.main()
