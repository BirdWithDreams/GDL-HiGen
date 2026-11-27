import sys
from pathlib import Path
from types import SimpleNamespace

import unittest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from check_heldout_loss import summarize_item


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.graph = SimpleNamespace(part_ls=[SimpleNamespace(part_id=0, num_nodes=2)])
        self.sample = SimpleNamespace(part_id=0, num_nodes=2, label=torch.tensor([1.]),
                                      edge_index_aug=torch.tensor([[1], [0]]))

    def test_reports_omitted_prefix(self):
        result = summarize_item([([self.sample], [], None)], [self.graph])[0]
        self.assertEqual((result['expected_prefixes'], result['retained_prefixes']), (2, 1))
        self.assertEqual(result['omitted_prefixes'], [[0, 1]])
        self.assertEqual(result['part_candidate_edges'], 1)

    def test_rejects_duplicate_and_nonfinite(self):
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            summarize_item([([self.sample, self.sample], [], None)], [self.graph])
        self.sample.label = torch.tensor([float('nan')])
        with self.assertRaisesRegex(ValueError, 'Non-finite'):
            summarize_item([([self.sample], [], None)], [self.graph])
