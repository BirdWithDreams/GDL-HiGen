import glob
import pickle
import unittest

import torch

from experiments.augmentation.prepare_orderings import KINDS, SEEDS, transform
from experiments.global_ordering.prepare import permute_all_levels
from experiments.partial_ordering.prepare import ordered_equal


class HeldoutOrderingTest(unittest.TestCase):
    def test_mappings_and_seed_repeatability(self):
        files = sorted(glob.glob('data/confirmatory_split/enzyme/model_higen_test_BFSDC_precompute/*.p'))
        if not files:
            self.skipTest('confirmatory cache unavailable')
        for path in files[:3]:
            with open(path, 'rb') as f:
                graph, = pickle.load(f)
            original = graph[-1].adj(True).clone()
            for seed in SEEDS:
                for kind in KINDS:
                    first, mapping = transform(graph, kind, seed)
                    second, repeat = transform(graph, kind, seed)
                    self.assertEqual(mapping, repeat)
                    self.assertTrue(ordered_equal(first, second))
                    leaf = torch.tensor(mapping['leaf_old_to_new'])
                    self.assertTrue(torch.equal(original, first[-1].adj(True)[leaf][:, leaf]))
                full, _, _ = permute_all_levels(graph, seed)
                prepared, _ = transform(graph, 'global', seed)
                self.assertTrue(ordered_equal(full, prepared))
            self.assertTrue(torch.equal(original, graph[-1].adj(True)))


if __name__ == '__main__':
    unittest.main()
