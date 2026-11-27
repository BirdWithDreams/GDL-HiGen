"""Build the 25/50/75% caches and verify both existing endpoints."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle
import shutil

import torch
import yaml

from experiments.partial_ordering.ordering import (
    METHOD, PERMUTATION_SEED, STRENGTHS, apply_partial_order, verify_hierarchy,
)

BASE = Path('data/confirmatory_split/enzyme')
GLOBAL = Path('data/confirmatory_global_5678')
BASE_CONFIG = Path('configs/higen_Enz_confirmatory_bfsdc.yaml')
GLOBAL_AUDIT = Path('results/confirmatory_global_split_audit_20261117.json')
SOURCE = ('ordering.py', 'prepare.py')
INTERMEDIATE = STRENGTHS[1:-1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def inventory(cache):
    return {str(path.relative_to(cache)): digest(path) for path in sorted(cache.rglob('*.p'))}


def write_json(path, record):
    with path.open('x') as output:
        json.dump(record, output, indent=2)
        output.write('\n')


def ordered_equal(first, second):
    for left, right in zip(first, second):
        if left is None and right is None:
            continue
        if left is None or right is None:
            return False
        components = [(left, right), *zip(left.part_ls, right.part_ls),
                      *zip(left.biparts_ls, right.biparts_ls)]
        for a, b in components:
            if a is None and b is None:
                continue
            if a is None or b is None or any(not torch.equal(getattr(a, attr), getattr(b, attr))
                                             for attr in ('edge_index', 'edge_weight', 'edge_feat')):
                return False
    return True


def prepare(output):
    base_inventory, full_inventory = inventory(BASE), inventory(GLOBAL / 'enzyme')
    global_manifest_file = GLOBAL / 'permutations.json'
    global_manifest = json.loads(global_manifest_file.read_text())
    original_audit = json.loads(GLOBAL_AUDIT.read_text())
    split_file = BASE / 'split_manifest.json'
    for cache, files, expected in ((BASE, base_inventory, original_audit['baseline']),
                                    (GLOBAL / 'enzyme', full_inventory, original_audit['arms']['global_5678'])):
        if (digest(cache / 'split_manifest.json') != expected['manifest_sha256']
                or identity(files) != expected['cache_inventory_sha256']):
            raise ValueError(f'Endpoint differs from audited inputs: {cache}')
    if (base_inventory != global_manifest['source_files'] or set(base_inventory) != set(full_inventory)
            or global_manifest['seed'] != PERMUTATION_SEED
            or digest(global_manifest_file) != original_audit['arms']['global_5678']['permutation_manifest_sha256']):
        raise ValueError('Global endpoint provenance differs from the split audit')

    config = yaml.safe_load(BASE_CONFIG.read_text())
    output.mkdir(parents=True, exist_ok=False)
    source = output / 'preparation_source'
    source.mkdir()
    for name in SOURCE:
        shutil.copyfile(Path(__file__).with_name(name), source / name)
    records = {p: {} for p in INTERMEDIATE}
    stats = {p: {} for p in STRENGTHS}
    for p in INTERMEDIATE:
        arm = output / f'p{p:03}'
        (arm / 'enzyme').mkdir(parents=True)
        shutil.copyfile(split_file, arm / 'enzyme/split_manifest.json')
        config['dataset']['data_path'] = str(arm) + '/'
        (arm / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))

    for split in ('train', 'dev', 'test'):
        folder = f'model_higen_{split}_BFSDC_precompute'
        totals = {p: {level: Counter() for level in ('leaf', 'parent')} for p in STRENGTHS}
        for p in INTERMEDIATE:
            (output / f'p{p:03}/enzyme' / folder).mkdir()
        for relative in (name for name in base_inventory if Path(name).parent.name == folder):
            with (BASE / relative).open('rb') as saved:
                old, = pickle.load(saved)
            with (GLOBAL / 'enzyme' / relative).open('rb') as saved:
                full, = pickle.load(saved)
            gid = str(old[-1].id)
            if str(full[-1].id) != gid:
                raise ValueError(f'Endpoint ID mismatch: {relative}')
            endpoint = global_manifest['old_to_new'][gid]
            parent_selected, leaf_selected = set(), [set() for _ in old[-1].part_ls]
            for p in STRENGTHS:
                new, mapping = apply_partial_order(old, endpoint, p, PERMUTATION_SEED)
                verify_hierarchy(old, new, mapping)
                selected_p = set(mapping['parent_selected'])
                selected_l = list(map(set, mapping['leaf_selected_by_old_part']))
                if not parent_selected <= selected_p or any(a - b for a, b in zip(leaf_selected, selected_l)):
                    raise ValueError(f'Non-nested selection: {gid}')
                parent_selected, leaf_selected = selected_p, selected_l
                for level in ('leaf', 'parent'):
                    totals[p][level].update(mapping[level])
                if p == 0 and (any(mapping[level]['moved'] for level in ('leaf', 'parent'))
                               or not ordered_equal(new, old)):
                    raise ValueError(f'0% endpoint differs: {gid}')
                if p == 100 and (any(mapping[key] != value for key, value in endpoint.items())
                                 or not ordered_equal(new, full)):
                    raise ValueError(f'100% endpoint differs: {gid}')
                if p in INTERMEDIATE:
                    records[p][gid] = mapping
                    with (output / f'p{p:03}/enzyme' / relative).open('xb') as saved:
                        pickle.dump([new], saved)
        for p in STRENGTHS:
            stats[p][split] = totals[p]

    arms = {}
    for p in INTERMEDIATE:
        arm = output / f'p{p:03}'
        write_json(arm / 'permutations.json', {'method': METHOD, 'seed': PERMUTATION_SEED,
                   'nominal_percent': p, 'old_to_new': records[p],
                   'split_counts': stats[p], 'endpoint_manifest_sha256': digest(global_manifest_file)})
        arms[p] = {'permutation_manifest_sha256': digest(arm / 'permutations.json'),
                   'cache_inventory_sha256': identity(inventory(arm / 'enzyme')),
                   'config_sha256': digest(arm / 'config.yaml')}
    write_json(output / 'preparation.json', {
        'method': METHOD, 'seed': PERMUTATION_SEED, 'split_seed': 1234,
        'split_manifest_sha256': digest(split_file), 'strengths': STRENGTHS,
        'graphs_checked_per_strength': len(base_inventory), 'split_counts': stats,
        'base_inventory_sha256': identity(base_inventory), 'global_inventory_sha256': identity(full_inventory),
        'global_permutation_manifest_sha256': digest(global_manifest_file), 'arms': arms,
        'source_sha256': {name: digest(source / name) for name in SOURCE},
    })
    print(f'Verified {len(base_inventory)} hierarchies at each of five strengths. Inputs: {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.output.resolve())


if __name__ == '__main__':
    main()
