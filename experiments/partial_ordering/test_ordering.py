"""Check subset selection and whether reconstructed orders reach training targets."""
from types import SimpleNamespace
import unittest

from easydict import EasyDict
import torch

from experiments.global_ordering.prepare import permute_all_levels
from experiments.partial_ordering.ordering import STRENGTHS, apply_partial_order, restrict_order, verify_hierarchy
from experiments.partial_ordering.prepare import ordered_equal
from tests.test_community_block import synthetic
from utils.graph_helper import HG
from utils.higen_data import get_augmented_graph


class PartialOrderingTests(unittest.TestCase):
    def test_nested_subsets_follow_endpoint_order(self):
        full = torch.tensor([2, 0, 5, 1, 7, 6, 3, 4])
        selected_before = set()
        for p in STRENGTHS:
            actual, selected = restrict_order(full, p, 5678, 'graph', 'parent')
            self.assertEqual(len(selected), p * len(full) // 100)
            self.assertTrue(selected_before <= set(selected))
            untouched = sorted(set(range(len(full))) - set(selected))
            self.assertEqual(actual[untouched].tolist(), untouched)
            self.assertEqual(sorted(selected, key=lambda i: actual[i]), sorted(selected, key=lambda i: full[i]))
            repeated, selected_again = restrict_order(full, p, 5678, 'graph', 'parent')
            self.assertEqual(selected_again, selected)
            self.assertTrue(torch.equal(actual, repeated))
            selected_before = set(selected)
        self.assertGreater(len({tuple(restrict_order(full, 50, seed, 'graph', 'parent')[1])
                                for seed in range(8)}), 1)
        self.assertEqual(restrict_order(torch.tensor([0]), 100, 0, 'graph', 'parent')[1], [])

    def test_hierarchy_endpoints_and_invariants(self):
        graph = synthetic()
        for old in (graph, HG([None, graph[-1].part_ls[0]], max_level=2, id='synthetic')):
            if old[-2] is None:
                # A one-slot leaf still uses the cached hierarchy's collated representation.
                from utils.graph_helper import collate_partitions
                old[-1] = collate_partitions(level=1, part_ls=[old[-1]], g_id='synthetic')
            for seed in range(4):
                full, parent, leaf = permute_all_levels(old, seed)
                endpoint = {'parent_old_to_new': parent.tolist(), 'leaf_old_to_new': leaf.tolist()}
                for p in STRENGTHS:
                    new, mapping = apply_partial_order(old, endpoint, p, seed)
                    verify_hierarchy(old, new, mapping)
                    if p == 0:
                        self.assertTrue(ordered_equal(old, new))
                    if p == 100:
                        self.assertTrue(ordered_equal(full, new))
                        self.assertEqual({key: mapping[key] for key in endpoint}, endpoint)
                    for level in ('parent', 'leaf'):
                        counts = mapping[level]
                        self.assertLessEqual(counts['moved'], counts['selected'])
                        self.assertLessEqual(counts['selected'], counts['eligible'] * p // 100)

    def test_intermediate_orders_change_leaf_candidate_labels(self):
        old = synthetic()
        cfg = SimpleNamespace(model=EasyDict(is_connected_graph=False, has_edge_weight=True,
                                             model_selfedge=False, use_gran_feat='only'))

        def labels(graph, part_id):
            part = graph[-1].part_ls[part_id]
            return [get_augmented_graph(
                part.adj(True), graph[-2], graph[-1].part_start_dict[part_id], i, part_id, 0, 1, True,
                16, 8, graph.sum_leafedges, torch.tensor(graph.num_leafedges // 2), cfg,
            ).label.tolist() for i in range(1, part.num_nodes)]

        for p in (50, 75):
            changed = False
            for seed in range(12):
                _, parent, leaf = permute_all_levels(old, seed)
                new, mapping = apply_partial_order(old, {'parent_old_to_new': parent.tolist(),
                                                          'leaf_old_to_new': leaf.tolist()}, p, seed)
                changed |= labels(old, 2) != labels(new, mapping['parent_old_to_new'][2])
            self.assertTrue(changed, f'{p}% leaf order left all labels unchanged')


if __name__ == '__main__':
    unittest.main()
