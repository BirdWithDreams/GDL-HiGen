"""Compose fixed-hierarchy community-block and leaf-node order permutations."""
import argparse
import hashlib
import json
import pickle
import shutil
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from utils.community_block import permute_community_blocks
from utils.within_community import permute_within_communities


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def permute_all_levels(graph, seed):
    block_graph, parent_map, block_leaf_map = permute_community_blocks(graph, seed)
    reordered, within_map = permute_within_communities(block_graph, seed)
    return reordered, parent_map, within_map[block_leaf_map]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', default='data/confirmatory_split/enzyme')
    p.add_argument('--output', required=True, help='New parent directory; contains enzyme/')
    p.add_argument('--seed', required=True, type=int)
    p.add_argument('--config', default='configs/higen_Enz_confirmatory_bfsdc.yaml')
    args = p.parse_args()
    if not 0 <= args.seed < 2**32:
        p.error('Seed must be between 0 and 2^32-1')
    source, output = Path(args.source).resolve(), Path(args.output).resolve()
    if output.exists() or output == source or source in output.parents or output in source.parents:
        p.error('Output must be new and separate from source')
    source_manifest = source / 'split_manifest.json'
    manifest = json.loads(source_manifest.read_text())
    if manifest.get('split_policy') != 'topology_grouped_v1':
        p.error('Expected topology-grouped source split')
    config = yaml.safe_load(Path(args.config).read_text())
    if config['dataset']['name'] != 'enzyme' or config['dataset']['node_order'] != 'BFSDC' or config['model']['node_order'] != 'BFSDC':
        p.error('Expected ENZYMES BFSDC configuration')
    if config['dataset']['is_overwrite_precompute'] or config['train']['is_resume'] or config['model']['is_connected_graph']:
        p.error('Expected false connectivity with cache overwrite and resume disabled')
    output.mkdir(parents=True, exist_ok=False)
    dest = output / 'enzyme'
    dest.mkdir()
    shutil.copyfile(source_manifest, dest / 'split_manifest.json')
    source_dir = output / 'preparation_source'
    for relative in ('experiments/global_ordering/prepare.py', 'utils/community_block.py',
                     'utils/within_community.py', 'utils/graph_helper.py'):
        target = source_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    source_files, records, seen = {}, {}, set()
    for split in ('train', 'dev', 'test'):
        folder = f'model_higen_{split}_BFSDC_precompute'
        files = sorted((source / folder).glob('*.p'))
        if not files:
            raise ValueError(f'Empty source cache: {folder}')
        (dest / folder).mkdir()
        split_ids = set()
        for path in files:
            source_files[str(path.relative_to(source))] = digest(path)
            with path.open('rb') as f:
                orders = pickle.load(f)
            if len(orders) != 1:
                raise ValueError(f'Expected one canonical order: {path}')
            old = orders[0]
            gid = str(old[-1].id)
            if gid in seen:
                raise ValueError(f'Duplicate graph ID {gid}')
            seen.add(gid)
            split_ids.add(gid)
            new, parent_map, leaf_map = permute_all_levels(old, args.seed)
            if not torch.equal(old[-1].adj(True), new[-1].adj(True)[leaf_map][:, leaf_map]):
                raise ValueError(f'Leaf adjacency changed: {gid}')
            if (old.n_levels != new.n_levels or old.num_leafedges != new.num_leafedges
                    or old.sum_leafedges != new.sum_leafedges):
                raise ValueError(f'Hierarchy totals changed: {gid}')
            old_parts, new_parts = old[-1].part_id_of_node, new[-1].part_id_of_node
            for i in range(old[-1].num_nodes):
                if int(parent_map[int(old_parts[i])]) != int(new_parts[int(leaf_map[i])]):
                    raise ValueError(f'Community assignment changed: {gid}')
            if old[-2] is not None:
                if not torch.equal(old[-2].adj(True), new[-2].adj(True)[parent_map][:, parent_map]):
                    raise ValueError(f'Parent block totals changed: {gid}')
                for i, part in enumerate(new[-1].part_ls):
                    if new[-2].child_part[i] is not part:
                        raise ValueError(f'Parent child part link changed: {gid}')
                for i, bipart in enumerate(new[-1].biparts_ls):
                    if new[-2].child_bipart[i] is not bipart:
                        raise ValueError(f'Parent bipart link changed: {gid}')
                    if bipart is not None and [int(bipart.part_left.part_id), int(bipart.part_right.part_id)] != new[-2].edge_index[:, i].tolist():
                        raise ValueError(f'Bipart endpoints changed: {gid}')
            records[gid] = {'parent_old_to_new': parent_map.tolist(), 'leaf_old_to_new': leaf_map.tolist()}
            with (dest / folder / path.name).open('xb') as f:
                pickle.dump([new], f)
        if split_ids != set(manifest['splits'][split]):
            raise ValueError(f'{split}: IDs do not match manifest')
    canonical = json.dumps(source_files, sort_keys=True, separators=(',', ':')).encode()
    source_snapshot = {str(path.relative_to(source_dir)): digest(path) for path in sorted(source_dir.rglob('*')) if path.is_file()}
    (output / 'permutations.json').write_text(json.dumps({
        'method': 'fixed_hierarchy_all_level', 'seed': args.seed,
        'seed_rule': 'block stream sha256(community-block:<seed>:<graph_id>); within stream sha256(<seed>:<graph_id>), first 8 bytes, NumPy default_rng; identity permutations rotated',
        'hierarchy': 'fixed; no Louvain rerun', 'source_manifest_sha256': digest(source_manifest),
        'source_cache_sha256': hashlib.sha256(canonical).hexdigest(), 'source_files': source_files,
        'preparation_source_sha256': source_snapshot, 'old_to_new': records}, indent=2) + '\n')
    config['dataset']['data_path'] = str(output) + '/'
    (output / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    print(f'Prepared and verified {len(records)} graphs: {output}', flush=True)


if __name__ == '__main__':
    main()
