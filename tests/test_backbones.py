"""Checks for the backbone-ablation arms: GRIT and GatedGCN+ (GPS layer without attention)."""
import unittest
from types import SimpleNamespace

import torch
from easydict import EasyDict as edict
from torch import nn
from torch_geometric.data import Data

import utils.arg_helper  # Register the activations used by GraphGPS.
from model_higen import Conditional_Graph_Gen
from utils.attention import bipart_attention_mask
from utils.encoder.rrwp_encoder import batched_full_rrwp, edges_to_pairs
from utils.gnn_model import GRITModel, GNN_Module
from utils.layer.gps_layer import GPSLayer


def reference_rrwp(edge_index, num_nodes, ksteps):
    """Dense restatement of GRIT's add_full_rrwp for one unweighted graph."""
    adj = torch.zeros(num_nodes, num_nodes)
    adj[edge_index[0], edge_index[1]] = 1.
    deg = adj.sum(dim=1)
    deg_inv = 1.0 / deg
    deg_inv[deg_inv == float('inf')] = 0
    adj = adj * deg_inv.view(-1, 1)
    pe = [torch.eye(num_nodes), adj]
    out = adj
    for _ in range(2, ksteps):
        out = out @ adj
        pe.append(out)
    pe = torch.stack(pe, dim=-1)
    return pe, torch.log(deg + 1)


def two_graph_batch():
    # Graph 0: path 0-1-2 plus a self loop on 2. Graph 1: one edge 3-4.
    edges = [(0, 1), (1, 0), (1, 2), (2, 1), (2, 2), (3, 4), (4, 3)]
    edge_index = torch.tensor(edges).t()
    return Data(num_nodes=5, edge_index=edge_index, edge_weight=torch.tensor([1, 1, 2, 2, 3, 1, 1]),
                batch=torch.tensor([0, 0, 0, 1, 1]))


def grit_config(dim=8, heads=2, layers=2):
    return edict(
        model=edict(node_feat_types=[], gnn_aug_part='GATgran', use_gran_feat='none',
                    edge_feat_dim=1),
        dataset=edict(),
        gt=edict(dim_hidden=dim, dim_inner=dim, n_heads=heads, layers=layers, dropout=0.0,
                 attn_dropout=0.0, layer_norm=False, batch_norm=True, act='relu'),
        grit=edict(ksteps=5),
        train=edict(),
    )


class RRWPTests(unittest.TestCase):
    def test_matches_reference_per_graph(self):
        data = two_graph_batch()
        out = batched_full_rrwp(data.edge_index, data.batch, data.num_nodes, ksteps=6)
        graphs = [(0, 3, data.edge_index[:, :5]), (3, 2, data.edge_index[:, 5:] - 3)]
        self.assertEqual(out['pair_index'].shape[1], 3 * 3 + 2 * 2)
        for start, size, edges in graphs:
            pe, log_deg = reference_rrwp(edges, size, 6)
            torch.testing.assert_close(out['abs_pe'][start:start + size], pe.diagonal().t())
            torch.testing.assert_close(out['log_deg'][start:start + size, 0], log_deg)
            for i in range(size):
                for j in range(size):
                    # GRIT orientation: pair (source j, target i) carries P^k[i, j].
                    hit = ((out['pair_index'][0] == start + j) & (out['pair_index'][1] == start + i))
                    self.assertEqual(int(hit.sum()), 1)
                    torch.testing.assert_close(out['pair_pe'][hit][0], pe[i, j])

    def test_no_pairs_across_graphs_and_edge_lookup(self):
        data = two_graph_batch()
        out = batched_full_rrwp(data.edge_index, data.batch, data.num_nodes, ksteps=4)
        src, dst = out['pair_index']
        self.assertTrue((data.batch[src] == data.batch[dst]).all())
        position = edges_to_pairs(data.edge_index, data.batch, out['local'], out['pair_id'])
        self.assertTrue((position >= 0).all())
        torch.testing.assert_close(out['pair_index'][:, position], data.edge_index)

    def test_weighted_option_uses_edge_weights(self):
        data = two_graph_batch()
        plain = batched_full_rrwp(data.edge_index, data.batch, 5, ksteps=3)
        weighted = batched_full_rrwp(data.edge_index, data.batch, 5, ksteps=3,
                                     edge_weight=data.edge_weight)
        torch.testing.assert_close(plain['log_deg'][:, 0], torch.log(torch.tensor([1., 2, 2, 1, 1]) + 1))
        torch.testing.assert_close(weighted['log_deg'][:, 0], torch.log(torch.tensor([1., 3, 5, 1, 1]) + 1))

    def test_empty_graph_and_attention_mask(self):
        parent = Data(num_nodes=5, edge_index=torch.tensor([[0, 1, 3], [1, 2, 4]]))
        batch = Data(num_nodes=8, parent_node_id=torch.tensor([0, 0, 1, 2, 2, 3, 4, 4]),
                     batch=torch.tensor([0, 0, 0, 0, 0, 1, 1, 1]),
                     edge_index=torch.zeros(2, 0, dtype=torch.long))
        mask = bipart_attention_mask(batch, parent)
        out = batched_full_rrwp(batch.edge_index, batch.batch, 8, ksteps=4, attn_mask=mask)
        src, dst = out['pair_index']
        community = batch.parent_node_id
        # Communities 0 and 2 are not neighbours; every other same-graph pair is kept.
        blocked = ((community[src] == 0) & (community[dst] == 2)) | ((community[src] == 2) & (community[dst] == 0))
        self.assertFalse(blocked.any())
        self.assertEqual(src.numel(), 25 - 2 * 2 * 2 + 9)
        self.assertTrue(((src == dst).sum() == 8))
        additive = torch.zeros(mask.shape).masked_fill(mask, -torch.inf)
        again = batched_full_rrwp(batch.edge_index, batch.batch, 8, ksteps=4, attn_mask=additive)
        torch.testing.assert_close(again['pair_index'], out['pair_index'])


class GRITModelTests(unittest.TestCase):
    def make_model(self, is_augmented=False, **kwargs):
        torch.manual_seed(5)
        model = GRITModel(grit_config(**kwargs), pre_emb_layer=None, is_augmented=is_augmented)
        return model

    def run_model(self, model, data, x):
        batch = data.clone()
        batch.x = x.clone()
        return model(batch)

    def test_leaves_higen_edges_untouched_and_is_finite(self):
        model = self.make_model(is_augmented=True)
        data = two_graph_batch()
        data.edge_index_aug = torch.tensor([[0, 2], [2, 0]])
        data.edge_weight_aug = torch.tensor([4., 4.])
        batch = data.clone()
        batch.x = torch.randn(5, 8, requires_grad=True)
        x_in = batch.x
        out = model(batch)
        torch.testing.assert_close(out.edge_index, data.edge_index)
        self.assertIsNone(out.get('edge_attr'))
        self.assertTrue(torch.isfinite(out.x).all())
        out.x.square().mean().backward()
        self.assertTrue(torch.isfinite(x_in.grad).all())
        last = f'layers.{len(model.layers) - 1}.'
        # pre_emb_forward is not called here; the last layer's pair output is unused (as in GRIT).
        unused = ('pre_emb_layer.', last + 'O_e.', last + 'batch_norm1_e.')
        missing = [name for name, p in model.named_parameters()
                   if p.grad is None and not name.startswith(unused)]
        self.assertEqual(missing, [])

    def test_permutation_equivariance_and_graph_independence(self):
        model = self.make_model()
        data = two_graph_batch()
        x = torch.randn(5, 8)
        model.train()
        self.run_model(model, data, x)  # Initialise lazy modules and running statistics.
        model.eval()
        expected = self.run_model(model, data, x).x.detach()

        perm = torch.tensor([2, 0, 1, 4, 3])  # new node n is old node perm[n]
        inverse = torch.empty_like(perm)
        inverse[perm] = torch.arange(5)
        permuted = data.clone()
        permuted.edge_index = inverse[data.edge_index]
        out = self.run_model(model, permuted, x[perm]).x
        torch.testing.assert_close(out, expected[perm])

        changed = x.clone()
        changed[3:] += 5.
        out = self.run_model(model, data, changed).x
        torch.testing.assert_close(out[:3], expected[:3])

    def test_bipart_mask_blocks_non_neighbouring_communities(self):
        model = self.make_model(layers=1)
        parent = Data(num_nodes=5, edge_index=torch.tensor([[0, 1, 3], [1, 2, 4]]))
        data = Data(num_nodes=8, parent_node_id=torch.tensor([0, 0, 1, 2, 2, 3, 4, 4]),
                    batch=torch.tensor([0, 0, 0, 0, 0, 1, 1, 1]),
                    edge_index=torch.tensor([[0, 1, 3, 4], [1, 0, 4, 3]]))
        data.attn_bias = bipart_attention_mask(data, parent)
        x = torch.randn(8, 8)
        model.train()
        self.run_model(model, data, x)
        model.eval()
        expected = self.run_model(model, data, x).x.detach()
        changed = x.clone()
        changed[3:5] += 10.  # community 2, not a neighbour of community 0
        out = self.run_model(model, data, changed).x
        torch.testing.assert_close(out[:2], expected[:2])
        unmasked = data.clone()
        del unmasked.attn_bias
        self.assertFalse(torch.allclose(self.run_model(model, unmasked, changed).x[:2],
                                        self.run_model(model, unmasked, x).x[:2]))

    def test_module_entry_point_and_mask_check(self):
        config = grit_config()
        module = GNN_Module(config, type='GRIT', is_augmented=True)
        self.assertIsInstance(module.GNN_model, GRITModel)
        generator = Conditional_Graph_Gen.__new__(Conditional_Graph_Gen)
        nn.Module.__init__(generator)
        generator.config = SimpleNamespace(model={'mask_bipart_attention': True},
                                           gt=SimpleNamespace(layer_type='CustomGatedGCN+Transformer'))
        seen = {}

        class Capture(nn.Module):
            type = 'GRIT'
            GNN_model = SimpleNamespace(global_model_type='GRIT')

            def forward(self, batch, **kwargs):
                seen['mask'] = batch.get('attn_bias')
                return batch

        generator.gnn_aug_bipart = Capture()
        parent = Data(num_nodes=5, edge_index=torch.tensor([[0, 1, 3], [1, 2, 4]]))
        batch = Data(num_nodes=8, parent_node_id=torch.tensor([0, 0, 1, 2, 2, 3, 4, 4]),
                     batch=torch.tensor([0, 0, 0, 0, 0, 1, 1, 1]))
        generator.get_bipart_embeddings(batch, parent)
        torch.testing.assert_close(seen['mask'], bipart_attention_mask(batch, parent))


class GatedGCNPlusTests(unittest.TestCase):
    def test_gps_layer_without_attention_is_gnn_plus_block(self):
        """GNN+ GatedGCN block (Luo et al., ICML 2025; GNNPlus/layer/gatedgcn_layer.py):
        x1 = x + Dropout(Act(BN(GatedGCN(x, e)))); x2 = BN1(x1); out = BN2(x2 + FFN(x2))."""
        torch.manual_seed(3)
        layer = GPSLayer(8, 'CustomGatedGCN', 'None', 2, batch_norm=True, dropout=0.0)
        self.assertIsNone(layer.self_attn)
        data = two_graph_batch()
        data.x = torch.randn(5, 8)
        data.edge_attr = torch.randn(7, 8)
        layer.train()
        layer(data.clone())
        layer.eval()
        out = layer(data.clone()).x

        conv = layer.local_model
        x, e = data.x, data.edge_attr
        h, _ = conv.propagate(data.edge_index, Bx=conv.B(x), Dx=conv.D(x), Ex=conv.E(x),
                              Ce=conv.C(e), e=e, Ax=conv.A(x), PE=None)
        h = x + torch.relu(conv.bn_node_x(h))
        h = layer.norm1_local(h)
        h = layer.norm2(h + layer._ff_block(h))
        torch.testing.assert_close(out, h)


if __name__ == '__main__':
    unittest.main()
