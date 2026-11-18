from types import SimpleNamespace
import unittest

from easydict import EasyDict
import torch

from model_higen import Edge_Link_Prediction
from utils.evaluate_metrics import select_checkpoints
from utils.graph_helper import Data2
from utils.higen_data import get_augmented_graph


def _entry(a, b):
    return {'mmd_a': a, 'mmd_b': b}


class PaperFidelityTests(unittest.TestCase):
    def test_select_checkpoints(self):
        dev = {10: _entry(0.1, 0.9), 20: _entry(0.1, 0.2), 30: _entry(0.9, 0.1)}
        test = {10: _entry(1., 2.), 20: _entry(3., 4.), 30: _entry(5., 6.)}
        for d in (dev, test):
            d[10]['epoch'] = 10
        # epoch 40 misses a stat in test and must be ignored
        dev[40] = _entry(0.0, 0.0)
        test[40] = {'mmd_a': 0.0}
        sel = select_checkpoints({'out_dev': dev, 'out_test': test}, ['mmd_a', 'mmd_b'])
        self.assertEqual(sel['epochs'], [10, 20, 30])
        self.assertEqual(sel['released']['mmd_a']['epoch'], 10)
        self.assertEqual(sel['released']['mmd_b']['epoch'], 30)
        self.assertEqual(sel['released']['mmd_a']['test'], 1.)
        self.assertEqual(sel['released']['mmd_b']['test'], 6.)
        self.assertEqual(sel['single']['epoch'], 20)
        self.assertEqual(sel['single']['test'], {'mmd_a': 3., 'mmd_b': 4.})
        self.assertEqual(sel['final']['epoch'], 30)
        empty = select_checkpoints({'out_dev': {}, 'out_test': {}}, ['mmd_a'])
        self.assertEqual(empty, {'epochs': [], 'released': {}, 'single': None, 'final': None})

    def _parent_lookup(self, flag):
        parent_graph = SimpleNamespace(x=torch.arange(10, dtype=torch.float).view(5, 2) + 100.)
        g_batch = SimpleNamespace(
            parent_node_id=torch.tensor([0, 0, 3, 3]),
            edge_index_aug=torch.tensor([[0, 2], [1, 3]]),
            edge_index_aug_batch=torch.tensor([0, 1]),
            num_nodes_aug_graph=torch.tensor([2., 2.]),
            remaining_weight=torch.tensor([1., 1.]),
            all_weight=torch.tensor([4., 4.]),
            cutset_weight=torch.tensor([2., 2.]),
            part_id=torch.tensor([0, 0]),
            ptr=torch.tensor([0, 2, 4]),
        )
        fake_self = SimpleNamespace(fix_parent_lookup=flag)
        return Edge_Link_Prediction.get_parent_context_of_node(fake_self, g_batch, parent_graph), parent_graph

    def test_parent_lookup(self):
        (out_off, pg) = self._parent_lookup(False)
        h_off = out_off[3]
        self.assertTrue(torch.equal(h_off[1, :2], pg.x[0]))
        (out_on, pg) = self._parent_lookup(True)
        h_on = out_on[3]
        self.assertTrue(torch.equal(h_on[0, :2], pg.x[0]))
        self.assertTrue(torch.equal(h_on[1, :2], pg.x[3]))

    def _loss(self, flag):
        fake_self = SimpleNamespace(to_model_selfedge=False, NLL_avg='adv', batch_size_tr=1,
                                    fix_loss_reduction=flag)
        g_batch = SimpleNamespace(
            num_parts_inlevel=torch.ones(2, dtype=torch.long),
            num_aug_edges=torch.ones(2, dtype=torch.long),
            num_nodes_of_part=torch.ones(2, dtype=torch.long),
            num_leafedges=torch.ones(2, dtype=torch.long),
            part_id=torch.tensor([0, 1]),
            bch_hg=torch.tensor([0, 0]),
        )
        nll = torch.tensor([0., 2.])
        return Edge_Link_Prediction.get_nll_avg_level(fake_self, nll, g_batch, 'part').item()

    def test_loss_reduction(self):
        self.assertAlmostEqual(self._loss(False), 2., places=4)
        self.assertAlmostEqual(self._loss(True), 1., places=4)

    def test_select_component(self):
        probs = torch.tensor([0.1, 0.7, 0.2])
        released = SimpleNamespace(gen_sampler='released')
        self.assertEqual(int(Edge_Link_Prediction._select_component(released, probs)), 1)
        anc = SimpleNamespace(gen_sampler='ancestral')
        probs = torch.tensor([0.7, 0.2, 0.1])
        torch.manual_seed(0)
        draws = torch.stack([Edge_Link_Prediction._select_component(anc, probs) for _ in range(2000)])
        freq = torch.bincount(draws, minlength=3).float() / 2000
        for f, p in zip(freq.tolist(), probs.tolist()):
            self.assertLess(abs(f - p), 0.05)

    def test_budget_reached(self):
        off = SimpleNamespace(leaf_stop_inclusive=False)
        on = SimpleNamespace(leaf_stop_inclusive=True)
        eq = (torch.tensor(5.), torch.tensor(5.))
        gt = (torch.tensor(6.), torch.tensor(5.))
        self.assertFalse(Edge_Link_Prediction._budget_reached(off, *eq))
        self.assertTrue(Edge_Link_Prediction._budget_reached(on, *eq))
        self.assertTrue(Edge_Link_Prediction._budget_reached(off, *gt))
        self.assertTrue(Edge_Link_Prediction._budget_reached(on, *gt))

    def _prefix_block(self, flag):
        cfg = EasyDict({'model': {'has_edge_weight': True, 'is_connected_graph': 1, 'model_selfedge': True,
                                  'use_gran_feat': 'only', 'fix_gen_prefix_block': flag}})
        parent = Data2(edge_index=torch.tensor([[0], [0]]), edge_weight=torch.tensor([5.]),
                       num_nodes=1, graph_name='p', id='g')
        empty = Data2(edge_index=torch.zeros([2, 0], dtype=torch.long), num_nodes=0, graph_name='e')
        g = get_augmented_graph(
            adj_full_part=empty.adj(is_weighted=True), parent_graph=parent, part_start=0,
            node_id_in_part=1, part_id_of_node=0, ord_=0, l_=1, no_self_edge=True, edge_feat_dim=8,
            max_num_nodes=4, sum_leafedges=torch.tensor(5), num_leafedges=torch.tensor(5),
            config=cfg, to_train=False)
        return set(map(tuple, g.edge_index.t().tolist()))

    def test_generation_prefix_block(self):
        self.assertEqual(self._prefix_block(True), {(0, 1), (1, 0), (1, 1)})
        self.assertEqual(self._prefix_block(False), {(0, 0), (1, 0)})


if __name__ == '__main__':
    unittest.main()
