import torch
from torch_geometric.utils import to_dense_batch


def bipart_attention_mask(batch, parent_graph):
    """Return a boolean MHA mask for same/neighboring parent communities.

    Parent IDs include the offsets assigned by HigenData.collate_fn.
    Only coarse edges are consulted,
    so candidate and target leaf edges cannot disclose held-out edge labels.
    PyTorch uses True for forbidden attention positions.
    """
    communities, valid = to_dense_batch(batch.parent_node_id, batch.batch, fill_value=0)
    adjacent = torch.eye(parent_graph.num_nodes, dtype=torch.bool, device=communities.device)
    source, target = parent_graph.edge_index
    adjacent[source, target] = True
    adjacent[target, source] = True
    allowed = adjacent[communities.unsqueeze(2), communities.unsqueeze(1)]
    # Give discarded padding queries valid keys, avoiding all-masked softmax rows.
    allowed = (allowed | ~valid.unsqueeze(2)) & valid.unsqueeze(1)
    return ~allowed
