"""Fixed-hierarchy leaf ordering for the two-level ENZYMES cache."""
import copy
import hashlib

import numpy as np
import torch

from utils.graph_helper import collate_partitions


def augmentation_epoch_seed(seed, epoch):
    """Domain-separated epoch seed; the permutation function also hashes graph ID.

    Epoch numbers are one-based. This stream is independent of loader sampling,
    training and generation RNGs and does not depend on graph iteration order.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError('Augmentation seed must be an integer in [0, 2**32)')
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
        raise ValueError('Augmentation epoch must be a positive integer')
    digest = hashlib.sha256(f'higen-within-augmentation-v1:{seed}:{epoch}'.encode()).digest()
    return int.from_bytes(digest, 'big')


def permute_within_communities(hg, seed):
    """Return a copied hierarchy and old-to-new leaf indices.

    The per-graph random stream depends on the graph ID, not file order. A
    non-singleton community is guaranteed a different order; an identity draw
    is replaced with a one-place rotation (so draws are not exactly uniform).
    """
    hg = copy.deepcopy(hg)
    leaf = hg[-1]
    if hg.n_levels not in (1, 2) or len(hg) != 2:
        raise ValueError('Only the two-slot ENZYMES hierarchy is supported')
    if any(x is not None for x in leaf.child_part + leaf.child_bipart):
        raise ValueError('Expected a leaf without descendants')
    allowed_leaf = {'biparts_ls', 'child_bipart', 'child_part', 'edge_attr_keys_extra', 'edge_feat', 'edge_index', 'edge_weight', 'graph_name', 'id', 'is_part', 'level', 'node_attr_keys_extra', 'node_id_in_part', 'num_nodes', 'ord', 'part_id_ls', 'part_id_of_node', 'part_ls', 'part_start_dict'}
    allowed_part = {'child_bipart', 'child_part', 'edge_attr_keys_extra', 'edge_feat', 'edge_index', 'edge_weight', 'graph_name', 'id', 'is_part', 'level', 'node_attr_keys_extra', 'num_nodes', 'ord', 'part_id'}
    allowed_bipart = {'child_bipart', 'edge_feat', 'edge_index', 'edge_weight', 'id', 'level', 'num_nodes', 'ord', 'part_left', 'part_right'}
    if set(leaf.keys()) - allowed_leaf or any(set(p.keys()) - allowed_part for p in leaf.part_ls) or any(set(b.keys()) - allowed_bipart for b in leaf.biparts_ls if b is not None):
        raise ValueError('Unsupported cached attributes; audit their permutation first')
    digest = hashlib.sha256(f'{seed}:{leaf.id}'.encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], 'big'))
    parts = leaf.part_ls
    maps = []
    global_map = torch.empty(leaf.num_nodes, dtype=torch.long)
    offset = 0
    for part in parts:
        n = part.num_nodes
        order = rng.permutation(n)
        if n > 1 and np.array_equal(order, np.arange(n)):
            order = np.roll(order, 1)
        # order lists old nodes in new order; inverse maps old indices to new.
        inverse = np.argsort(order)
        local_map = torch.as_tensor(inverse, dtype=torch.long)
        maps.append(local_map)
        global_map[offset:offset+n] = local_map + offset
        part.edge_index = local_map[part.edge_index]
        part.child_part = [part.child_part[i] for i in order]
        offset += n
    if offset != leaf.num_nodes:
        raise ValueError('Partition sizes do not match leaf graph')
    biparts = leaf.biparts_ls
    for bipart in biparts:
        if bipart is None:
            continue
        left, right = int(bipart.part_left.part_id), int(bipart.part_right.part_id)
        bipart.edge_index = torch.stack((maps[left][bipart.edge_index[0]], maps[right][bipart.edge_index[1]]))
        bipart.part_left, bipart.part_right = parts[left], parts[right]
    rebuilt = collate_partitions(level=leaf.level, part_ls=parts, bipart_ls=biparts, g_id=leaf.id)
    if hg[-2] is not None:
        parent = hg[-2]
        parent.child_part = parts
        parent.child_bipart = biparts
        if len(parent.part_ls) != 1 or parent.part_ls[0].num_nodes != parent.num_nodes:
            raise ValueError('Expected one root community at the parent level')
        parent.part_ls[0].child_part = list(parts)
        parent.part_ls[0].child_bipart = list(biparts)
    hg[-1] = rebuilt
    return hg, global_map
