import unittest

import torch
from easydict import EasyDict
from types import SimpleNamespace

from experiments.global_ordering.prepare import permute_all_levels
from tests.test_community_block import synthetic
from utils.higen_data import get_augmented_graph


class GlobalOrderingTests(unittest.TestCase):
    def test_fixed_hierarchy_and_mapping(self):
        old = synthetic()
        alternatives = set()
        for seed in range(8):
            new, parent_map, leaf_map = permute_all_levels(old, seed)
            repeated, again_parent, again_leaf = permute_all_levels(old, seed)
            self.assertTrue(torch.equal(parent_map, again_parent))
            self.assertTrue(torch.equal(leaf_map, again_leaf))
            self.assertTrue(torch.equal(new[-1].adj(True), repeated[-1].adj(True)))
            self.assertTrue(torch.equal(old[-1].adj(True), new[-1].adj(True)[leaf_map][:, leaf_map]))
            self.assertTrue(torch.equal(old[-2].adj(True), new[-2].adj(True)[parent_map][:, parent_map]))
            self.assertEqual(old.sum_leafedges, new.sum_leafedges)
            for i, old_part in enumerate(old[-1].part_id_of_node):
                self.assertEqual(int(parent_map[int(old_part)]), int(new[-1].part_id_of_node[int(leaf_map[i])]))
            for index, part in enumerate(new[-1].part_ls):
                self.assertIs(new[-2].child_part[index], part)
            for index, bp in enumerate(new[-1].biparts_ls):
                self.assertIs(new[-2].child_bipart[index], bp)
                if bp is not None:
                    self.assertEqual([int(bp.part_left.part_id), int(bp.part_right.part_id)], new[-2].edge_index[:, index].tolist())
            alternatives.add(tuple(leaf_map.tolist()))
        self.assertGreater(len(alternatives), 1)

    def test_targets_change_in_actual_augmentation(self):
        old = synthetic()
        new, _, _ = permute_all_levels(old, 2)
        cfg = SimpleNamespace(model=EasyDict(is_connected_graph=False, has_edge_weight=True, model_selfedge=True, use_gran_feat='only'))
        def targets(graph):
            adj = graph[-2].part_ls[0].adj(True)
            return [float(get_augmented_graph(adj.clone(), graph.get_root_graph(), 0, i, 0, 0, 0, False,
                                              16, 8, graph.sum_leafedges,
                                              torch.tensor(graph.num_leafedges // 2), cfg).self_weight)
                    for i in range(3)]
        self.assertNotEqual(targets(old), targets(new))

    def test_unknown_attribute_rejected(self):
        graph = synthetic()
        graph[-1].part_ls[0].unsupported = torch.zeros(2)
        with self.assertRaisesRegex(ValueError, 'Unsupported'):
            permute_all_levels(graph, 1)


if __name__ == '__main__':
    unittest.main()
