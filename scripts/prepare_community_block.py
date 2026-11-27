"""Build an independently stored, fixed-hierarchy block-order ENZYMES cache."""
import argparse
import hashlib
import json
import pickle
import shutil
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.community_block import permute_community_blocks


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', default='data/confirmatory_split/enzyme')
    p.add_argument('--output', required=True, help='New dataset parent; contains enzyme/')
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--config', default='configs/higen_Enz_paper.yaml')
    a = p.parse_args()
    if not 0 <= a.seed < 2**32:
        p.error('Seed must be between 0 and 2^32-1')
    source, output = Path(a.source).resolve(), Path(a.output).resolve()
    config = yaml.safe_load(Path(a.config).read_text())
    if config['dataset']['name'] != 'enzyme' or config['dataset']['node_order'] != 'BFSDC' or config['model']['node_order'] != 'BFSDC':
        p.error('Expected ENZYMES BFSDC base configuration')
    if output == source or source in output.parents or output in source.parents:
        p.error('Output must be separate from source')
    if output.exists():
        p.error('Output exists; choose a new directory')
    source_manifest = source / 'split_manifest.json'
    manifest = json.loads(source_manifest.read_text())
    if manifest.get('split_policy') != 'topology_grouped_v1':
        p.error('Expected the topology-grouped split')
    output.mkdir(parents=True, exist_ok=False)
    dest = output / 'enzyme'
    dest.mkdir()
    shutil.copyfile(source_manifest, dest / 'split_manifest.json')
    records, source_hashes, seen = {}, {}, set()
    for split in ('train', 'dev', 'test'):
        folder = f'model_higen_{split}_BFSDC_precompute'
        files = sorted((source / folder).glob('*.p'))
        if not files:
            raise ValueError(f'Missing source cache: {folder}')
        (dest / folder).mkdir()
        split_ids = set()
        for path in files:
            source_hashes[str(path.relative_to(source))] = file_hash(path)
            with path.open('rb') as f:
                orders = pickle.load(f)
            if len(orders) != 1:
                raise ValueError('Expected one canonical ordering')
            old = orders[0]
            gid = str(old[-1].id)
            if gid in seen:
                raise ValueError(f'Duplicate graph ID: {gid}')
            seen.add(gid)
            split_ids.add(gid)
            new, parent_map, leaf_map = permute_community_blocks(old, a.seed)
            if not torch.equal(old[-1].adj(True), new[-1].adj(True)[leaf_map][:, leaf_map]):
                raise ValueError(f'Leaf adjacency changed: {gid}')
            if old.n_levels != new.n_levels or old.num_leafedges != new.num_leafedges or old.sum_leafedges != new.sum_leafedges:
                raise ValueError(f'Hierarchy totals changed: {gid}')
            for old_id, old_part in enumerate(old[-1].part_ls):
                new_part = new[-1].part_ls[parent_map[old_id]]
                if not torch.equal(old_part.adj(True), new_part.adj(True)):
                    raise ValueError(f'Internal order or weights changed: {gid}/{old_id}')
                start = old[-1].part_start_dict[old_id]
                new_start = new[-1].part_start_dict[int(parent_map[old_id])]
                if not torch.equal(leaf_map[start:start + old_part.num_nodes], torch.arange(old_part.num_nodes) + new_start):
                    raise ValueError(f'Internal node order changed: {gid}/{old_id}')
            if old[-2] is not None:
                if not torch.equal(old[-2].adj(True), new[-2].adj(True)[parent_map][:, parent_map]):
                    raise ValueError(f'Parent block totals changed: {gid}')
                for i, bp in enumerate(new[-1].biparts_ls):
                    if new[-2].child_bipart[i] is not bp:
                        raise ValueError(f'Parent bipartite link changed: {gid}')
                    if bp is not None and [int(bp.part_left.part_id), int(bp.part_right.part_id)] != new[-2].edge_index[:, i].tolist():
                        raise ValueError(f'Bipartite endpoints changed: {gid}')
            records[gid] = {'parent_old_to_new': parent_map.tolist(), 'leaf_old_to_new': leaf_map.tolist()}
            with (dest / folder / path.name).open('xb') as f:
                pickle.dump([new], f)
        if split_ids != set(manifest['splits'][split]):
            raise ValueError(f'{split} cache IDs differ from split manifest')
    canonical = json.dumps(source_hashes, sort_keys=True, separators=(',', ':')).encode()
    (output / 'permutations.json').write_text(json.dumps({
        'method': 'community_block_fixed_hierarchy', 'seed': a.seed,
        'seed_rule': 'sha256(community-block:<seed>:<graph_id>), first 8 bytes, numpy default_rng; identity replaced by rotation',
        'source_manifest_sha256': file_hash(source_manifest),
        'source_cache_sha256': hashlib.sha256(canonical).hexdigest(),
        'source_files': source_hashes, 'old_to_new': records}, indent=2) + '\n')
    config['dataset']['data_path'] = str(output) + '/'
    config['dataset']['is_overwrite_precompute'] = False
    config['model']['is_connected_graph'] = False
    (output / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    print(f'Prepared and checked {len(records)} graphs in {output}', flush=True)


if __name__ == '__main__':
    main()
