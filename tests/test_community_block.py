import unittest
from types import SimpleNamespace

import torch
from easydict import EasyDict

from utils.community_block import permute_community_blocks
from utils.graph_helper import Data2, Bipart, HG, collate_partitions
from utils.higen_data import get_augmented_graph


def synthetic():
    parts = []
    # Each block is a path of a different size, so parent targets differ.
    for part_id, n in enumerate((2, 3, 4)):
        edges = [(i, j) for i in range(n) for j in range(n) if abs(i - j) == 1]
        index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        parts.append(Data2(level=1, ord=0, id='synthetic', is_part=True, part_id=part_id,
                           num_nodes=n, edge_index=index, edge_weight=torch.ones(len(edges)),
                           edge_feat=torch.zeros(len(edges), 0), child_part=[None] * n,
                           child_bipart=[None] * len(edges)))
    pairs = [(i, j) for i in range(3) for j in range(3)]
    parent_index = torch.tensor(pairs, dtype=torch.long).t().contiguous()
    weights = torch.tensor([1 if i != j else i + 1 for i, j in pairs], dtype=torch.float)
    bps = []
    for i, j in pairs:
        if i == j:
            bps.append(None)
        else:
            bps.append(Bipart(level=1, ord=0, id='synthetic', num_nodes=2,
                              part_left=parts[i], part_right=parts[j],
                              edge_index=torch.tensor([[0], [0]]), edge_weight=torch.ones(1),
                              edge_feat=torch.zeros(1, 0), child_bipart=[None]))
    root = Data2(level=0, ord=0, id='synthetic', is_part=True, part_id=0,
                 num_nodes=3, edge_index=parent_index, edge_weight=weights,
                 edge_feat=torch.zeros(9, 0), child_part=parts, child_bipart=bps)
    parent = collate_partitions(level=0, part_ls=[root], bipart_ls=[None], g_id='synthetic')
    leaf = collate_partitions(level=1, part_ls=parts, bipart_ls=bps, g_id='synthetic')
    return HG([parent, leaf], max_level=2, id='synthetic')


class CommunityBlockTests(unittest.TestCase):
    def test_small_graph_invariants_and_distinct_seeds(self):
        old = synthetic()
        maps = set()
        for seed in range(8):
            new, pm, lm = permute_community_blocks(old, seed)
            again, pm2, lm2 = permute_community_blocks(old, seed)
            self.assertTrue(torch.equal(pm, pm2) and torch.equal(lm, lm2))
            self.assertTrue(torch.equal(new[-1].adj(True), again[-1].adj(True)))
            self.assertTrue(torch.equal(old[-1].adj(True), new[-1].adj(True)[lm][:, lm]))
            self.assertTrue(torch.equal(old[-2].adj(True), new[-2].adj(True)[pm][:, pm]))
            self.assertEqual(old.sum_leafedges, new.sum_leafedges)
            self.assertNotEqual(pm.tolist(), list(range(3)))
            maps.add(tuple(pm.tolist()))
            for old_id, part in enumerate(old[-1].part_ls):
                new_part = new[-1].part_ls[int(pm[old_id])]
                start = old[-1].part_start_dict[old_id]
                new_start = new[-1].part_start_dict[int(pm[old_id])]
                self.assertEqual(lm[start:start + part.num_nodes].tolist(), list(range(new_start, new_start + part.num_nodes)))
                self.assertTrue(torch.equal(part.adj(True), new_part.adj(True)))
                self.assertIs(new[-2].child_part[int(pm[old_id])], new_part)
            for i, bp in enumerate(new[-1].biparts_ls):
                self.assertIs(new[-2].child_bipart[i], bp)
                if bp is not None:
                    self.assertEqual([int(bp.part_left.part_id), int(bp.part_right.part_id)], new[-2].edge_index[:, i].tolist())
        self.assertGreater(len(maps), 1)

    def test_candidate_target_changes_at_parent_level(self):
        old = synthetic()
        new, _, _ = permute_community_blocks(old, 2)
        # The normal augmentation routine constructs parent autoregressive labels.
        config = SimpleNamespace(model=EasyDict(is_connected_graph=False, has_edge_weight=True,
                                                model_selfedge=True, use_gran_feat='only'))
        old_adj, new_adj = old[-2].part_ls[0].adj(True), new[-2].part_ls[0].adj(True)
        self.assertFalse(torch.equal(old_adj, new_adj))
        # Distinct first-node diagonal targets follow the changed parent order.
        old_targets = torch.diag(old_adj)
        new_targets = torch.diag(new_adj)
        self.assertFalse(torch.equal(old_targets, new_targets))
        def targets(graph, adj):
            root = graph.get_root_graph()
            return [float(get_augmented_graph(adj.clone(), root, 0, i, 0, 0, 0, False,
                                              16, 8, graph.sum_leafedges,
                                              torch.tensor(graph.num_leafedges // 2), config).self_weight)
                    for i in range(3)]
        self.assertNotEqual(targets(old, old_adj), targets(new, new_adj))

    def test_unknown_cached_attribute_rejected(self):
        graph = synthetic()
        graph[-1].part_ls[0].unhandled = torch.zeros(2)
        with self.assertRaisesRegex(ValueError, 'Unsupported leaf'):
            permute_community_blocks(graph, 1)


if __name__ == '__main__':
    unittest.main()
