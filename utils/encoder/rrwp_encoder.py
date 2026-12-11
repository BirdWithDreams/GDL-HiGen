"""Relative random-walk probabilities (RRWP) for the GRIT backbone.

Follows ``add_full_rrwp`` (grit/transform/rrwp.py) and ``RRWPLinearEdgeEncoder``
with ``pad_to_full_graph=True`` (grit/encoder/rrwp_encoder.py) from
https://github.com/LiamMa/GRIT (MIT License, Copyright (c) 2023 Liheng Ma).

The reference computes RRWP once per graph in a dataset transform. HiGen builds
its partial graphs on the fly during autoregressive training and generation, so
here RRWP is computed per batch, on the model's device, from dense padded
adjacencies. The values are the same: for every ordered pair of nodes (i, j) in a
graph, ``P^k[i, j]`` for ``k = 0..ksteps-1`` with ``P = D^-1 A``.
"""
import torch
from torch_geometric.utils import to_dense_adj, to_dense_batch


@torch.no_grad()
def batched_full_rrwp(edge_index, batch, num_nodes, ksteps, edge_weight=None,
                      add_identity=True, attn_mask=None):
    """RRWP over all node pairs of each graph in a batch.

    Pair orientation matches GRIT: ``pair_index[0]`` is the key/source ``j`` and
    ``pair_index[1]`` the query/target ``i``; the pair's value is ``P^k[i, j]``.

    ``attn_mask`` is an optional ``[B, N_max, N_max]`` mask indexed as
    (graph, query, key), where True means forbidden (the convention of
    ``utils.attention.bipart_attention_mask``). A float mask is read as additive,
    with ``-inf`` forbidden. Forbidden pairs are dropped from the pair set, as in
    GRIT's ``masked_rrwp_linear`` encoder.

    Returns a dict with
        abs_pe     [num_nodes, ksteps]   diagonal of the RRWP tensor
        log_deg    [num_nodes, 1]        log(1 + degree), as GRIT's transform
        pair_index [2, num_pairs]        global node ids (source, target)
        pair_pe    [num_pairs, ksteps]
        pair_id    [B, N_max, N_max]     position of (graph, i, j) in the pair list, -1 if absent
        local      [num_nodes]           index of each node inside its graph
    """
    device = edge_index.device
    with torch.autocast(device_type=device.type, enabled=False):
        node_ids = torch.arange(num_nodes, device=device)
        _, valid = to_dense_batch(node_ids, batch)
        num_graphs, n_max = valid.shape
        counts = valid.sum(dim=1)
        ptr = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
        local = node_ids - ptr[batch]

        weight = None if edge_weight is None else edge_weight.float()
        adj = to_dense_adj(edge_index, batch, edge_attr=weight,
                           max_num_nodes=n_max, batch_size=num_graphs).float()
        if edge_weight is None:
            adj = (adj > 0).float()  # GRIT uses unit weights when a graph has none.

        deg = adj.sum(dim=2)
        deg_inv = torch.where(deg > 0, 1.0 / deg.clamp(min=1e-12), torch.zeros_like(deg))
        transition = adj * deg_inv.unsqueeze(-1)

        pe_list = []
        start = 0
        if add_identity:
            pe_list.append(torch.eye(n_max, device=device).expand(num_graphs, n_max, n_max))
            start = 1
        out = transition
        pe_list.append(transition)
        for _ in range(start + 1, ksteps):
            out = out @ transition
            pe_list.append(out)
        pe = torch.stack(pe_list, dim=-1)  # [B, N, N, K]

        abs_pe = pe.diagonal(dim1=1, dim2=2).transpose(1, 2)[valid]  # [num_nodes, K]
        log_deg = torch.log(deg + 1)[valid].unsqueeze(-1)

        allowed = valid.unsqueeze(2) & valid.unsqueeze(1)
        if attn_mask is not None:
            forbidden = attn_mask if attn_mask.dtype == torch.bool else torch.isneginf(attn_mask)
            if tuple(forbidden.shape) != (num_graphs, n_max, n_max):
                raise ValueError(f'Attention mask shape {tuple(forbidden.shape)} does not match '
                                 f'the batch ({num_graphs}, {n_max}, {n_max})')
            allowed = allowed & ~forbidden
        b, i, j = allowed.nonzero(as_tuple=True)
        pair_index = torch.stack([ptr[b] + j, ptr[b] + i], dim=0)
        pair_pe = pe[b, i, j]
        pair_id = torch.full((num_graphs, n_max, n_max), -1, dtype=torch.long, device=device)
        pair_id[b, i, j] = torch.arange(b.numel(), device=device)

    return dict(abs_pe=abs_pe, log_deg=log_deg, pair_index=pair_index,
                pair_pe=pair_pe, pair_id=pair_id, local=local)


def edges_to_pairs(edge_index, batch, local, pair_id):
    """Pair-list position of each edge (source, target), or -1 if the pair was masked."""
    src, dst = edge_index
    return pair_id[batch[dst], local[dst], local[src]]
