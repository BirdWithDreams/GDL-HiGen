import unittest
import torch

from scripts.audit_generation_budgets import compare_blocks


class GenerationBudgetTests(unittest.TestCase):
    def test_detects_community_and_bipartite_weight_errors(self):
        parent = torch.tensor([[1., 2.], [2., 0.]])
        leaf = torch.tensor([[0., 1., 2.], [1., 0., 0.], [2., 0., 0.]])
        parts, biparts = compare_blocks(parent, leaf, [2, 1])
        self.assertTrue(all(x['parent_weight'] == x['child_weight'] for x in parts + biparts))
        leaf[0, 1] = leaf[1, 0] = 2
        leaf[0, 2] = leaf[2, 0] = 1
        parts, biparts = compare_blocks(parent, leaf, [2, 1])
        self.assertNotEqual(parts[0]['parent_weight'], parts[0]['child_weight'])
        self.assertNotEqual(biparts[0]['parent_weight'], biparts[0]['child_weight'])

    def test_rejects_inconsistent_sizes(self):
        with self.assertRaises(ValueError):
            compare_blocks(torch.zeros(2, 2), torch.zeros(2, 2), [1, 2])


if __name__ == '__main__':
    unittest.main()
