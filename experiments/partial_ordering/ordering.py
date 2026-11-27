"""Restrict a fixed-hierarchy all-level permutation to nested subsets."""
import copy
import hashlib

import numpy as np
import torch

from utils.community_block import BIPART_KEYS, GRAPH_KEYS, PART_KEYS
from utils.graph_helper import collate_partitions

STRENGTHS = (0, 25, 50, 75, 100)
PERMUTATION_SEED = 5678
METHOD = 'nested_restriction_of_fixed_hierarchy_all_level_v1'


def restrict_order(full_map, percent, seed, graph_id, unit):
    """Take the endpoint order on a seeded subset, occupying its original slots."""
    n = len(full_map)
    if percent not in STRENGTHS or not torch.equal(full_map.sort().values, torch.arange(n)):
        raise ValueError('Expected a supported strength and a bijective endpoint mapping')
    if n < 2:
        return torch.arange(n), []
    entropy = hashlib.sha256(f'partial-order:{seed}:{graph_id}:{unit}'.encode()).digest()
    priority = np.random.default_rng(int.from_bytes(entropy[:8], 'big')).permutation(n)
    selected = torch.tensor(sorted(priority[:percent * n // 100]), dtype=torch.long)
    new_map = torch.arange(n)
    new_map[selected[full_map[selected].argsort()]] = selected
    return new_map, selected.tolist()


def apply_partial_order(graph, endpoint, percent, seed):
    """Return the reordered hierarchy and per-graph mappings/exposure counts."""
    result = copy.deepcopy(graph)
    parent, leaf = result
    parts, biparts = leaf.part_ls, leaf.biparts_ls
    root_parts = parent.part_ls if parent is not None else []
    if (result.n_levels not in (1, 2) or not parts
            or (parent is None and len(parts) != 1)
            or (parent is not None and (len(root_parts) != 1 or parent.num_nodes != len(parts)))
            or [int(part.part_id) for part in parts] != list(range(len(parts)))):
        raise ValueError('Unsupported ENZYMES hierarchy')
    if (any(set(level.keys()) - GRAPH_KEYS for level in result if level is not None)
            or any(set(part.keys()) - PART_KEYS for part in parts + root_parts)
            or any(set(bp.keys()) - BIPART_KEYS for bp in biparts if bp is not None)
            or any(child is not None for child in leaf.child_part + leaf.child_bipart)):
        raise ValueError('Unsupported cached attributes or leaf descendants')
    parent_map, parent_selected = restrict_order(
        torch.tensor(endpoint['parent_old_to_new']), percent, seed, leaf.id, 'parent')
    full_leaf = torch.tensor(endpoint['leaf_old_to_new'])
    if len(parent_map) != len(parts) or not torch.equal(full_leaf.sort().values, torch.arange(leaf.num_nodes)):
        raise ValueError('Endpoint dimensions do not match hierarchy')

    local_maps, selected_by_part = [], []
    eligible = selected = moved = 0
    for old_id, part in enumerate(parts):
        start = leaf.part_start_dict[old_id]
        ranks = full_leaf[start:start + part.num_nodes]
        local_map, chosen = restrict_order(ranks - ranks.min(), percent, seed, leaf.id, f'leaf:{old_id}')
        local_maps.append(local_map)
        selected_by_part.append(chosen)
        eligible += part.num_nodes if part.num_nodes > 1 else 0
        selected += len(chosen)
        moved += int((local_map != torch.arange(part.num_nodes)).sum())
        part.edge_index = local_map[part.edge_index]
        part.child_part = [part.child_part[i] for i in local_map.argsort().tolist()]

    for bp in biparts:
        if bp is not None:
            left, right = int(bp.part_left.part_id), int(bp.part_right.part_id)
            bp.edge_index = torch.stack((local_maps[left][bp.edge_index[0]], local_maps[right][bp.edge_index[1]]))

    new_parts = [parts[i] for i in parent_map.argsort().tolist()]
    for new_id, part in enumerate(new_parts):
        part.part_id = new_id
    result[-1] = collate_partitions(level=leaf.level, part_ls=new_parts, bipart_ls=biparts, g_id=leaf.id)
    leaf_map = torch.cat([local_map + result[-1].part_start_dict[int(parent_map[i])]
                          for i, local_map in enumerate(local_maps)])
    if parent is not None:
        root = root_parts[0]
        root.edge_index = parent_map[root.edge_index]
        root.child_part = list(new_parts)
        root.child_bipart = list(biparts)
        result[-2] = collate_partitions(level=parent.level, part_ls=[root],
                                        bipart_ls=parent.biparts_ls, g_id=parent.id)
    record = {
        'parent_old_to_new': parent_map.tolist(), 'leaf_old_to_new': leaf_map.tolist(),
        'parent_selected': parent_selected, 'leaf_selected_by_old_part': selected_by_part,
        'leaf': {'eligible': eligible, 'selected': selected, 'moved': moved},
        'parent': {'eligible': len(parts) if len(parts) > 1 else 0,
                   'selected': len(parent_selected), 'moved': int((parent_map != torch.arange(len(parts))).sum())},
    }
    return result, record


def verify_hierarchy(old, new, mapping):
    """Check weighted adjacency, membership and consistent hierarchical links."""
    pm = torch.tensor(mapping['parent_old_to_new'])
    lm = torch.tensor(mapping['leaf_old_to_new'])
    if (old.n_levels, old.num_leafnodes, old.num_leafedges, old.sum_leafedges) != (
            new.n_levels, new.num_leafnodes, new.num_leafedges, new.sum_leafedges):
        raise ValueError('Hierarchy totals changed')
    before, after = old[-1], new[-1]
    if (not torch.equal(lm.sort().values, torch.arange(before.num_nodes))
            or not torch.equal(before.adj(True), after.adj(True)[lm][:, lm])
            or not torch.equal(pm[torch.as_tensor(before.part_id_of_node)],
                               torch.as_tensor(after.part_id_of_node)[lm])):
        raise ValueError('Weighted leaf structure or membership changed')
    if old[-2] is None:
        return
    parent = new[-2]
    if not torch.equal(old[-2].adj(True), parent.adj(True)[pm][:, pm]):
        raise ValueError('Weighted parent structure changed')
    for index, part in enumerate(after.part_ls):
        if parent.child_part[index] is not part or parent.part_ls[0].child_part[index] is not part:
            raise ValueError('Parent-to-part link changed')
    for index, bp in enumerate(after.biparts_ls):
        if parent.child_bipart[index] is not bp or parent.part_ls[0].child_bipart[index] is not bp:
            raise ValueError('Parent-to-bipart link changed')
        if bp is not None:
            left, right = parent.edge_index[:, index].tolist()
            if bp.part_left is not after.part_ls[left] or bp.part_right is not after.part_ls[right]:
                raise ValueError('Incorrect bipart endpoints')
