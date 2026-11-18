import unittest
from types import SimpleNamespace

import torch
from torch import nn
from torch_geometric.data import Data

import utils.arg_helper  # Register the activations used by GraphGPS.
from model_higen import Conditional_Graph_Gen
from utils.attention import bipart_attention_mask
from utils.layer.gps_layer import GPSLayer


def example():
    # Graph 1 has community path 0--1--2. Graph 2 has communities 3--4.
    parent = Data(num_nodes=5, edge_index=torch.tensor([[0, 1, 3], [1, 2, 4]]))
    batch = Data(num_nodes=8, parent_node_id=torch.tensor([0, 0, 1, 2, 2, 3, 4, 4]),
                 batch=torch.tensor([0, 0, 0, 0, 0, 1, 1, 1]))
    return batch, parent


class CapturingGPS(nn.Module):
    def __init__(self):
        super().__init__()
        self.type = 'GPSModel'
        self.GNN_model = SimpleNamespace(global_model_type='BiasedTransformer')
        self.mask = None

    def forward(self, batch, **kwargs):
        mask = batch.get('attn_bias')
        self.mask = mask.clone() if mask is not None else None
        return batch


class BipartAttentionTests(unittest.TestCase):
    def test_parent_neighbors_and_padding(self):
        batch, parent = example()
        mask = bipart_attention_mask(batch, parent)
        expected = torch.zeros(5, 5, dtype=torch.bool)
        expected[:2, 3:] = True
        expected[3:, :2] = True
        self.assertEqual(tuple(mask.shape), (2, 5, 5))
        torch.testing.assert_close(mask[0], expected)
        self.assertFalse(mask[1, :3, :3].any())
        self.assertTrue(mask[1, :, 3:].all())
        self.assertFalse(mask[1, 3:, :3].any())
        self.assertFalse(mask.diagonal(dim1=1, dim2=2)[0].any())

    def test_leaf_labels_do_not_control_mask(self):
        batch, parent = example()
        expected = bipart_attention_mask(batch, parent)
        batch.label = torch.ones(8)
        batch.edge_index = torch.tensor([[0, 3], [3, 0]])
        torch.testing.assert_close(bipart_attention_mask(batch, parent), expected)
        parent.edge_index = torch.cat([parent.edge_index, torch.tensor([[0], [2]])], dim=1)
        self.assertFalse(bipart_attention_mask(batch, parent)[0].any())

    def test_attention_weights_padding_and_gradients(self):
        for bias_type in ('boolean', 'additive'):
            with self.subTest(bias_type=bias_type):
                torch.manual_seed(11)
                batch, parent = example()
                batch.x = torch.randn(8, 8, requires_grad=True)
                features = batch.x
                batch.attn_bias = bipart_attention_mask(batch, parent)
                if bias_type == 'additive':
                    batch.attn_bias = torch.zeros(batch.attn_bias.shape).masked_fill(batch.attn_bias, -torch.inf)
                # Exercise padding repair even if the upstream mask fully blocks
                # discarded padding queries.
                batch.attn_bias[1, 3:, :] = True if bias_type == 'boolean' else -torch.inf
                layer = GPSLayer(8, 'None', 'BiasedTransformer', 2, batch_norm=False,
                                 dropout=0, attn_dropout=0, log_attn_weights=True)
                layer.eval()
                output = layer(batch).x
                self.assertTrue(torch.isfinite(output).all())
                self.assertEqual(layer.attn_weights[0, :, :2, 3:].count_nonzero().item(), 0)
                self.assertEqual(layer.attn_weights[1, :, :3, 3:].count_nonzero().item(), 0)
                output.square().mean().backward()
                self.assertTrue(torch.isfinite(features.grad).all())

                changed, parent = example()
                changed.x = features.detach().clone()
                changed.x[3:5] += 10
                changed.attn_bias = bipart_attention_mask(changed, parent)
                # One layer cannot transmit features directly from community 2 to 0.
                torch.testing.assert_close(layer(changed).x[:2], output.detach()[:2])

    def test_plain_transformer_ignores_structural_bias(self):
        torch.manual_seed(11)
        batch, parent = example()
        batch.x = torch.randn(8, 8)
        features = batch.x.clone()
        layer = GPSLayer(8, 'None', 'Transformer', 2, batch_norm=False,
                         dropout=0, attn_dropout=0, log_attn_weights=True)
        layer.eval()
        expected = layer(batch).x.detach()
        batch, _ = example()
        batch.x = features
        batch.attn_bias = torch.ones(2, 5, 5, dtype=torch.bool)
        torch.testing.assert_close(layer(batch).x, expected)
        self.assertGreater(layer.attn_weights[0, :, :2, 3:].sum().item(), 0)
        self.assertEqual(layer.attn_weights[1, :, :3, 3:].count_nonzero().item(), 0)

    def test_biased_transformer_without_bias_keeps_padding_fallback(self):
        torch.manual_seed(11)
        batch, _ = example()
        batch.x = torch.randn(8, 8, requires_grad=True)
        features = batch.x
        layer = GPSLayer(8, 'None', 'BiasedTransformer', 2, batch_norm=False,
                         dropout=0, attn_dropout=0, log_attn_weights=True)
        output = layer(batch).x
        self.assertTrue(torch.isfinite(output).all())
        self.assertEqual(layer.attn_weights[1, :, :3, 3:].count_nonzero().item(), 0)
        output.square().mean().backward()
        self.assertTrue(torch.isfinite(features.grad).all())

    def test_common_bipart_entry_point_and_legacy_opt_out(self):
        generator = Conditional_Graph_Gen.__new__(Conditional_Graph_Gen)
        nn.Module.__init__(generator)
        generator.config = SimpleNamespace(model={'mask_bipart_attention': True},
                                           gt=SimpleNamespace(layer_type='CustomGatedGCN+BiasedTransformer'))
        generator.gnn_aug_bipart = CapturingGPS()
        batch, parent = example()
        expected = bipart_attention_mask(batch, parent)
        generator.get_bipart_embeddings(batch, parent)
        torch.testing.assert_close(generator.gnn_aug_bipart.mask, expected)
        self.assertIsNone(batch.get('attn_bias'))
        # BiasedTransformer defaults to creating the mask without an explicit flag.
        generator.config.model = {}
        generator.get_bipart_embeddings(batch, parent)
        torch.testing.assert_close(generator.gnn_aug_bipart.mask, expected)
        generator.config.model = {'mask_bipart_attention': False}
        generator.get_bipart_embeddings(batch, parent)
        self.assertIsNone(generator.gnn_aug_bipart.mask)
        generator.config.model = {}
        generator.config.gt.layer_type = 'CustomGatedGCN+Transformer'
        generator.gnn_aug_bipart.GNN_model.global_model_type = 'Transformer'
        generator.get_bipart_embeddings(batch, parent)
        self.assertIsNone(generator.gnn_aug_bipart.mask)
        generator.config.model = {'mask_bipart_attention': True}
        with self.assertRaisesRegex(ValueError, 'requires GraphGPS BiasedTransformer'):
            generator.get_bipart_embeddings(batch, parent)


if __name__ == '__main__':
    unittest.main()
