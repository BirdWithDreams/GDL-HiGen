"""Verify prepared held-out caches against source and recorded audits."""
import argparse
import hashlib
import json
from pathlib import Path

from experiments.augmentation.prepare_orderings import KINDS, SEEDS, digest


def inventory(cache):
    return {str(p.relative_to(cache)): digest(p) for p in sorted(cache.rglob('*.p'))}


def identity(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def verify(inputs, source):
    audit = json.loads((inputs / 'split_audit.json').read_text())
    targets = json.loads((inputs / 'targets_audit.json').read_text())
    source_files = inventory(source)
    manifest = json.loads((source / 'split_manifest.json').read_text())
    manifest_hash = digest(source / 'split_manifest.json')
    if (audit['split_seed'] != 1234 or audit['baseline']['manifest_sha256'] != manifest_hash
            or audit['baseline']['cache_inventory_sha256'] != identity(source_files)
            or audit['baseline']['cross_split']['matches']):
        raise ValueError('Baseline cache no longer matches independent audit')
    ids = {gid for values in manifest['splits'].values() for gid in values}
    heldout = set(manifest['splits']['dev']) | set(manifest['splits']['test'])
    summary = {}
    for seed in SEEDS:
        for kind in KINDS:
            name = f'{kind}_{seed}'
            cache = inputs / name / 'enzyme'
            perm_path = inputs / name / 'permutations.json'
            record = json.loads(perm_path.read_text())
            arm, target = audit['arms'][name], targets['arms'][name]
            current = inventory(cache)
            if (record['seed'] != seed or record['kind'] != kind
                    or record['source_manifest_sha256'] != manifest_hash
                    or digest(cache / 'split_manifest.json') != manifest_hash
                    or record['source_files'] != source_files or record['files'] != current
                    or set(record['old_to_new']) != ids
                    or arm['cache_inventory_sha256'] != identity(current)
                    or arm['manifest_sha256'] != manifest_hash or arm['cross_split']['matches']
                    or arm['same_id_isomorphism_checks'] != len(ids)
                    or arm['permutation_manifest_sha256'] != digest(perm_path)
                    or target['permutation_manifest_sha256'] != digest(perm_path)):
                raise ValueError(f'Cache or audit changed: {name}')
            if any(current[k] != v for k, v in source_files.items() if '/model_higen_train_' in '/' + k):
                raise ValueError(f'Training cache changed: {name}')
            movement = {}
            for level in ('parent', 'leaf'):
                maps = [record['old_to_new'][gid][level + '_old_to_new'] for gid in heldout]
                moved = sum(sum(i != j for i, j in enumerate(mapping)) for mapping in maps)
                total = sum(map(len, maps))
                movement[level] = {'moved': moved, 'total_positions': total,
                                   'fraction': moved / total if total else None}
            summary[name] = movement
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--source', type=Path, default=Path('data/confirmatory_split/enzyme'))
    args = parser.parse_args()
    print(json.dumps(verify(args.inputs, args.source), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
