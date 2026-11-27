import glob
import pickle
import unittest

import torch

from utils.within_community import permute_within_communities


class WithinCommunityTest(unittest.TestCase):
    def test_cached_graphs_preserve_structure_and_links(self):
        paths = sorted(glob.glob('data/paper_split/enzyme/model_higen_train_BFSDC_precompute/*.p'))
        if not paths:
            self.skipTest('ENZYMES cache not available')
        for path in paths[:12]:
            with open(path, 'rb') as f:
                old = pickle.load(f)[0]
            new, mapping = permute_within_communities(old, 42)
            repeat, repeat_mapping = permute_within_communities(old, 42)
            self.assertTrue(torch.equal(mapping, repeat_mapping))
            self.assertTrue(torch.equal(old[-1].adj(is_weighted=True), new[-1].adj(is_weighted=True)[mapping][:, mapping]))
            self.assertTrue(torch.equal(new[-1].adj(is_weighted=True), repeat[-1].adj(is_weighted=True)))
            for part in new[-1].part_ls:
                start = new[-1].part_start_dict[part.part_id]
                n = part.num_nodes
                self.assertEqual(set(mapping[start:start+n].tolist()), set(range(start, start+n)))
                if n > 1:
                    self.assertNotEqual(mapping[start:start+n].tolist(), list(range(start, start+n)))
                if new[-2] is not None:
                    self.assertIs(new[-2].child_part[part.part_id], part)
            if new[-2] is not None:
                self.assertTrue(torch.equal(old[-2].adj(is_weighted=True), new[-2].adj(is_weighted=True)))
                for i, bipart in enumerate(new[-1].biparts_ls):
                    self.assertIs(new[-2].child_bipart[i], bipart)
                    if bipart is not None:
                        self.assertIs(bipart.part_left, new[-1].part_ls[int(bipart.part_left.part_id)])
                        self.assertIs(bipart.part_right, new[-1].part_ls[int(bipart.part_right.part_id)])


if __name__ == '__main__':
    unittest.main()
