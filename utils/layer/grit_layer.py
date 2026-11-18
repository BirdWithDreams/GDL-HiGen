"""GRIT transformer layer, ported for the HiGen backbone ablation.

Source: Ma et al., "Graph Inductive Biases in Transformers without Message
Passing" (ICML 2023), https://github.com/LiamMa/GRIT, file
``grit/layer/grit_layer.py`` (MIT License, Copyright (c) 2023 Liheng Ma).

Changes from the reference implementation, none of which alter the arithmetic:
- The layer takes explicit tensors instead of a GraphGym batch, so that the
  full pair index used for attention never replaces HiGen's ``edge_index``.
- ``opt_einsum`` contractions are written with ``torch.einsum``.
- The GraphGym ``cfg`` object is replaced by keyword arguments with the
  reference defaults (``grit/config/gt_config.py``).
- Options that the reference ZINC/peptides configs do not use (Graphormer
  attention, rezero) are omitted.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.graphgym.register as register
from torch_scatter import scatter, scatter_add, scatter_max


def pyg_softmax(src, index, num_nodes):
    """Sparse softmax over entries that share the same ``index`` (reference copy)."""
    out = src - scatter_max(src, index, dim=0, dim_size=num_nodes)[0][index]
    out = out.exp()
    return out / (scatter_add(out, index, dim=0, dim_size=num_nodes)[index] + 1e-16)


class MultiHeadAttentionLayerGritSparse(nn.Module):
    """GRIT attention: pair-conditioned scores that also update pair features."""

    def __init__(self, in_dim, out_dim, num_heads, use_bias=False, clamp=5.,
                 dropout=0., act='relu', edge_enhance=True):
        super().__init__()
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.dropout = nn.Dropout(dropout)
        self.clamp = np.abs(clamp) if clamp is not None else None
        self.edge_enhance = edge_enhance

        self.Q = nn.Linear(in_dim, out_dim * num_heads, bias=True)
        self.K = nn.Linear(in_dim, out_dim * num_heads, bias=use_bias)
        self.E = nn.Linear(in_dim, out_dim * num_heads * 2, bias=True)
        self.V = nn.Linear(in_dim, out_dim * num_heads, bias=use_bias)
        nn.init.xavier_normal_(self.Q.weight)
        nn.init.xavier_normal_(self.K.weight)
        nn.init.xavier_normal_(self.E.weight)
        nn.init.xavier_normal_(self.V.weight)

        self.Aw = nn.Parameter(torch.zeros(self.out_dim, self.num_heads, 1))
        nn.init.xavier_normal_(self.Aw)
        self.act = register.act_dict[act]() if act is not None else nn.Identity()

        if self.edge_enhance:
            self.VeRow = nn.Parameter(torch.zeros(self.out_dim, self.num_heads, self.out_dim))
            nn.init.xavier_normal_(self.VeRow)

    def forward(self, x, pair_index, pair_attr):
        """
        x          : [num_nodes, in_dim]
        pair_index : [2, num_pairs]; row 0 is the key/source, row 1 the query/target
        pair_attr  : [num_pairs, in_dim]
        """
        num_nodes = x.shape[0]
        Q_h = self.Q(x).view(-1, self.num_heads, self.out_dim)
        K_h = self.K(x).view(-1, self.num_heads, self.out_dim)
        V_h = self.V(x).view(-1, self.num_heads, self.out_dim)
        E = self.E(pair_attr).view(-1, self.num_heads, self.out_dim * 2)

        src, dst = pair_index
        score = K_h[src] + Q_h[dst]
        E_w, E_b = E[:, :, :self.out_dim], E[:, :, self.out_dim:]
        score = score * E_w
        score = torch.sqrt(torch.relu(score)) - torch.sqrt(torch.relu(-score))  # signed sqrt
        score = score + E_b
        score = self.act(score)
        e_t = score
        e_out = score.flatten(1)

        score = torch.einsum('ehd,dhc->ehc', score, self.Aw)
        if self.clamp is not None:
            score = torch.clamp(score, min=-self.clamp, max=self.clamp)
        score = pyg_softmax(score, dst, num_nodes)
        score = self.dropout(score)
        self.attn = score

        msg = V_h[src] * score
        h_out = torch.zeros_like(V_h)
        scatter(msg, dst, dim=0, out=h_out, reduce='add')
        if self.edge_enhance:
            row_v = scatter(e_t * score, dst, dim=0, dim_size=num_nodes, reduce='add')
            h_out = h_out + torch.einsum('nhd,dhc->nhc', row_v, self.VeRow)
        return h_out, e_out


class GritTransformerLayer(nn.Module):
    """GRIT layer: attention + degree scaler + FFN; updates node and pair states."""

    def __init__(self, in_dim, out_dim, num_heads, dropout=0.0, attn_dropout=0.0,
                 layer_norm=False, batch_norm=True, residual=True, act='relu',
                 norm_e=True, O_e=True, update_e=True, bn_momentum=0.1, bn_no_runner=False,
                 attn_act='relu', clamp=5., edge_enhance=True, deg_scaler=True, use_bias=False):
        super().__init__()
        if layer_norm and batch_norm:
            raise ValueError('Cannot apply two types of normalization together')
        self.num_heads = num_heads
        self.dropout = dropout
        self.residual = residual
        self.layer_norm = layer_norm
        self.batch_norm = batch_norm
        self.update_e = update_e
        self.deg_scaler = deg_scaler
        self.act = register.act_dict[act]()

        self.attention = MultiHeadAttentionLayerGritSparse(
            in_dim=in_dim, out_dim=out_dim // num_heads, num_heads=num_heads,
            use_bias=use_bias, dropout=attn_dropout, clamp=clamp, act=attn_act,
            edge_enhance=edge_enhance)

        head_dim = out_dim // num_heads * num_heads
        self.O_h = nn.Linear(head_dim, out_dim)
        self.O_e = nn.Linear(head_dim, out_dim) if O_e else nn.Identity()

        if self.deg_scaler:
            self.deg_coef = nn.Parameter(torch.zeros(1, head_dim, 2))
            nn.init.xavier_normal_(self.deg_coef)

        if self.layer_norm:
            self.layer_norm1_h = nn.LayerNorm(out_dim)
            self.layer_norm1_e = nn.LayerNorm(out_dim) if norm_e else nn.Identity()
            self.layer_norm2_h = nn.LayerNorm(out_dim)
        if self.batch_norm:
            bn = dict(track_running_stats=not bn_no_runner, eps=1e-5, momentum=bn_momentum)
            self.batch_norm1_h = nn.BatchNorm1d(out_dim, **bn)
            self.batch_norm1_e = nn.BatchNorm1d(out_dim, **bn) if norm_e else nn.Identity()
            self.batch_norm2_h = nn.BatchNorm1d(out_dim, **bn)

        self.FFN_h_layer1 = nn.Linear(out_dim, out_dim * 2)
        self.FFN_h_layer2 = nn.Linear(out_dim * 2, out_dim)

    def forward(self, x, pair_index, pair_attr, log_deg):
        h_in1, e_in1 = x, pair_attr
        h_attn, e_attn = self.attention(x, pair_index, pair_attr)

        h = h_attn.view(x.shape[0], -1)
        h = F.dropout(h, self.dropout, training=self.training)
        if self.deg_scaler:
            h = torch.stack([h, h * log_deg], dim=-1)
            h = (h * self.deg_coef).sum(dim=-1)
        h = self.O_h(h)

        e = F.dropout(e_attn, self.dropout, training=self.training)
        e = self.O_e(e)

        if self.residual:
            h = h_in1 + h
            e = e + e_in1
        if self.layer_norm:
            h = self.layer_norm1_h(h)
            e = self.layer_norm1_e(e)
        if self.batch_norm:
            h = self.batch_norm1_h(h)
            e = self.batch_norm1_e(e)

        h_in2 = h
        h = self.FFN_h_layer1(h)
        h = self.act(h)
        h = F.dropout(h, self.dropout, training=self.training)
        h = self.FFN_h_layer2(h)
        if self.residual:
            h = h_in2 + h
        if self.layer_norm:
            h = self.layer_norm2_h(h)
        if self.batch_norm:
            h = self.batch_norm2_h(h)

        return h, (e if self.update_e else e_in1)
