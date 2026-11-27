"""Fixed-hierarchy permutation of leaf-community blocks for ENZYMES."""
import copy
import hashlib

import numpy as np
import torch

from utils.graph_helper import collate_partitions

GRAPH_KEYS = {'biparts_ls', 'child_bipart', 'child_part', 'edge_attr_keys_extra', 'edge_feat', 'edge_index', 'edge_weight', 'graph_name', 'id', 'is_part', 'level', 'node_attr_keys_extra', 'node_id_in_part', 'num_nodes', 'ord', 'part_id_ls', 'part_id_of_node', 'part_ls', 'part_start_dict'}
PART_KEYS = {'child_bipart', 'child_part', 'edge_attr_keys_extra', 'edge_feat', 'edge_index', 'edge_weight', 'graph_name', 'id', 'is_part', 'level', 'node_attr_keys_extra', 'num_nodes', 'ord', 'part_id'}
BIPART_KEYS = {'child_bipart', 'edge_feat', 'edge_index', 'edge_weight', 'id', 'level', 'num_nodes', 'ord', 'part_left', 'part_right'}


def permute_community_blocks(hg, seed):
    """Return copied hierarchy, old-to-new parent map and old-to-new leaf map.

    Uses a per-graph SHA-256-derived stream. Identity permutations are replaced
    with a rotation for multiple blocks, so the resulting law is not uniform.
    Single-level and single-community graphs retain their order.
    """
    hg = copy.deepcopy(hg)
    leaf = hg[-1]
    if hg.n_levels not in (1, 2) or len(hg) != 2:
        raise ValueError('Only the two-slot ENZYMES hierarchy is supported')
    if set(leaf.keys()) - GRAPH_KEYS or any(set(p.keys()) - PART_KEYS for p in leaf.part_ls) or any(set(b.keys()) - BIPART_KEYS for b in leaf.biparts_ls if b is not None):
        raise ValueError('Unsupported leaf attributes; audit before permutation')
    if any(x is not None for x in leaf.child_part + leaf.child_bipart):
        raise ValueError('Expected a leaf without descendants')
    parts = leaf.part_ls
    n = len(parts)
    if n == 0 or [int(p.part_id) for p in parts] != list(range(n)):
        raise ValueError('Expected consecutive leaf community IDs')
    if hg[-2] is None:
        if n != 1:
            raise ValueError('Single-level graph must have one community')
        return hg, torch.tensor([0]), torch.arange(leaf.num_nodes)
    parent = hg[-2]
    if set(parent.keys()) - GRAPH_KEYS or len(parent.part_ls) != 1:
        raise ValueError('Unsupported parent graph')
    root = parent.part_ls[0]
    if set(root.keys()) - PART_KEYS or parent.num_nodes != n or root.num_nodes != n:
        raise ValueError('Unsupported parent partition')
    if len(parent.edge_index[0]) != len(leaf.biparts_ls) or len(root.child_bipart) != len(leaf.biparts_ls):
        raise ValueError('Parent edges and bipartite blocks are not aligned')
    if not torch.equal(parent.edge_index, root.edge_index) or not torch.equal(parent.edge_weight, root.edge_weight):
        raise ValueError('Parent and root partition disagree')
    for index, bp in enumerate(leaf.biparts_ls):
        edge = parent.edge_index[:, index].tolist()
        if bp is None:
            if edge[0] != edge[1]:
                raise ValueError('Missing off-diagonal bipartite block')
        elif (int(bp.part_left.part_id), int(bp.part_right.part_id)) != tuple(edge):
            raise ValueError('Bipartite block endpoints do not match parent edge')
    entropy = hashlib.sha256(f'community-block:{seed}:{leaf.id}'.encode()).digest()
    order = np.random.default_rng(int.from_bytes(entropy[:8], 'big')).permutation(n)
    if n > 1 and np.array_equal(order, np.arange(n)):
        order = np.roll(order, 1)
    parent_map = torch.as_tensor(np.argsort(order).copy(), dtype=torch.long)
    new_offsets = {}
    offset = 0
    for old_id in order:
        new_offsets[int(old_id)] = offset
        offset += parts[int(old_id)].num_nodes
    leaf_map = torch.empty(leaf.num_nodes, dtype=torch.long)
    for old_id, part in enumerate(parts):
        start = int(leaf.part_start_dict[old_id])
        leaf_map[start:start + part.num_nodes] = torch.arange(part.num_nodes) + new_offsets[old_id]
    new_parts = [parts[int(i)] for i in order]
    for new_id, part in enumerate(new_parts):
        part.part_id = new_id
    root.edge_index = parent_map[root.edge_index]
    root.child_part = list(new_parts)
    root.child_bipart = list(leaf.biparts_ls)
    new_leaf = collate_partitions(level=leaf.level, part_ls=new_parts, bipart_ls=leaf.biparts_ls, g_id=leaf.id)
    new_parent = collate_partitions(level=parent.level, part_ls=[root], bipart_ls=parent.biparts_ls, g_id=parent.id)
    hg[-2], hg[-1] = new_parent, new_leaf
    return hg, parent_map, leaf_map
