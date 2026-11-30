"""Build fixed held-out ordering caches for the augmentation study."""
import argparse
import hashlib
import json
import pickle
import shutil
from pathlib import Path

import torch

from experiments.global_ordering.prepare import permute_all_levels
from experiments.partial_ordering.ordering import apply_partial_order, verify_hierarchy
from experiments.partial_ordering.prepare import ordered_equal
from utils.community_block import permute_community_blocks
from utils.within_community import permute_within_communities

SEEDS = (7678, 7679, 7680)
KINDS = ('within', 'block', 'partial50', 'global')
SPLITS = ('train', 'dev', 'test')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def transform(old, kind, seed):
    """Return a verified hierarchy, mappings, and (for partial) selection counts."""
    n_parts, n_nodes = len(old[-1].part_ls), old[-1].num_nodes
    if kind == 'within':
        new, leaf = permute_within_communities(old, seed)
        parent = torch.arange(n_parts)
    elif kind == 'block':
        new, parent, leaf = permute_community_blocks(old, seed)
    elif kind in ('global', 'partial50'):
        full, parent, leaf = permute_all_levels(old, seed)
        endpoint = {'parent_old_to_new': parent.tolist(), 'leaf_old_to_new': leaf.tolist()}
        if kind == 'partial50':
            new, record = apply_partial_order(old, endpoint, 50, seed)
            verify_hierarchy(old, new, record)
            return new, record
        rebuilt, record = apply_partial_order(old, endpoint, 100, seed)
        if not ordered_equal(rebuilt, full):
            raise ValueError('100% partial endpoint differs from all-level order')
        new = full
    else:
        raise ValueError(f'Unknown ordering: {kind}')
    if len(leaf) != n_nodes:
        raise ValueError('Wrong leaf mapping size')
    mapping = {'parent_old_to_new': parent.tolist(), 'leaf_old_to_new': leaf.tolist()}
    verify_hierarchy(old, new, mapping)
    return new, mapping


def prepare(source, output):
    source, output = source.resolve(), output.resolve()
    if output.exists() or source == output or source in output.parents or output in source.parents:
        raise ValueError('Output must be new and separate from the source cache')
    manifest_path = source / 'split_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('split_policy') != 'topology_grouped_v1':
        raise ValueError('Expected topology-grouped split')
    output.mkdir(parents=True)
    records = {}
    for seed in SEEDS:
        for kind in KINDS:
            name = f'{kind}_{seed}'
            cache = output / name / 'enzyme'
            cache.mkdir(parents=True)
            shutil.copyfile(manifest_path, cache / 'split_manifest.json')
            records[name] = {'seed': seed, 'kind': kind, 'old_to_new': {}, 'files': {}, 'source_files': {}}
            for split in SPLITS:
                (cache / f'model_higen_{split}_BFSDC_precompute').mkdir()
    for split in SPLITS:
        folder = f'model_higen_{split}_BFSDC_precompute'
        paths = sorted((source / folder).glob('*.p'))
        ids = set()
        for path in paths:
            with path.open('rb') as f:
                orders = pickle.load(f)
            if len(orders) != 1:
                raise ValueError('Expected one input ordering')
            old = orders[0]
            gid = str(old[-1].id)
            if gid in ids:
                raise ValueError(f'Duplicate graph ID: {gid}')
            ids.add(gid)
            for seed in SEEDS:
                for kind in KINDS:
                    name = f'{kind}_{seed}'
                    target = output / name / 'enzyme' / folder / path.name
                    if split == 'train':
                        shutil.copyfile(path, target)
                        mapping = {'parent_old_to_new': list(range(len(old[-1].part_ls))),
                                   'leaf_old_to_new': list(range(old[-1].num_nodes))}
                    else:
                        new, mapping = transform(old, kind, seed)
                        with target.open('xb') as f:
                            pickle.dump([new], f)
                    records[name]['old_to_new'][gid] = {'split': split, **mapping}
                    relative = str(target.relative_to(target.parents[1]))
                    records[name]['files'][relative] = digest(target)
                    records[name]['source_files'][relative] = digest(path)
        if ids != set(manifest['splits'][split]) or len(paths) != len(ids):
            raise ValueError(f'{split} graph IDs do not match the split manifest')
    for name, record in records.items():
        record['source_manifest_sha256'] = digest(manifest_path)
        record['scope'] = 'dev/test reordered; training cache copied unchanged'
        (output / name / 'permutations.json').write_text(json.dumps(record, indent=2, sort_keys=True) + '\n')
    print(f'Prepared {len(records)} ordering caches in {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('data/confirmatory_split/enzyme'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.output)


if __name__ == '__main__':
    main()
