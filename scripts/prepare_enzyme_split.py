"""Create a reproducible ENZYMES split from existing precomputed graphs."""
import argparse
import glob
import json
import os
import pickle
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation_audit import group_topologies, audit_cross_split_topology


def grouped_split(graphs, seed):
    """Shuffle exact topology groups; allocate to greatest fractional deficit."""
    groups = group_topologies(graphs)
    n = len(graphs)
    train_pool = int(n * .8)
    dev = int(train_pool * .2)
    targets = {'train': train_pool - dev, 'dev': dev, 'test': n - train_pool}
    if len(groups) < 3 or min(targets.values()) == 0:
        raise ValueError('Need at least three topology groups and positive split targets')
    shuffled = [list(g) for g in groups]
    random.Random(seed).shuffle(shuffled)
    splits = {name: [] for name in ('train', 'dev', 'test')}
    assigned = []
    for group in shuffled:
        # Largest fraction of a target still unfilled; fixed order breaks ties.
        name = max(splits, key=lambda s: (targets[s] - len(splits[s])) / targets[s])
        splits[name].extend(group)
        assigned.append({'split': name, 'ids': group})
    if any(not members for members in splits.values()):
        raise ValueError('Grouped allocation produced an empty split; choose another seed')
    return splits, assigned, targets


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', default='data/enzyme')
    p.add_argument('--output', default='data/paper_split/enzyme')
    p.add_argument('--raw', default='data/ENZYMES.pkl')
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--topology-grouped', action='store_true',
                   help='Keep isomorphic leaf topologies together; use a new output')
    a = p.parse_args()
    out = Path(a.output).resolve()
    source = Path(a.source).resolve()
    if out.exists():
        raise SystemExit(f'{out} already exists; choose a new output directory')
    if out == source or source in out.parents or out in source.parents:
        raise SystemExit('Output must be separate from the source dataset')
    files = sorted(glob.glob(os.path.join(source, 'model_higen_train_BFSDC_precompute', '*.p')) +
                   glob.glob(os.path.join(source, 'model_higen_test_BFSDC_precompute', '*.p')))
    if not files:
        raise SystemExit('No precomputed train/test graphs found')
    by_id, graphs = {}, {}
    for file in files:
        with open(file, 'rb') as f:
            item = pickle.load(f)
        gid = str(item[0][-1].id)
        if gid in by_id:
            raise SystemExit(f'Duplicate graph ID: {gid}')
        by_id[gid] = file
        if a.topology_grouped:
            graphs[gid] = item[0].to_networkx(level='leaf', add_node_parts=True, add_child_cluster=True)
    with open(a.raw, 'rb') as f:
        raw = pickle.load(f)
    expected = {f'enz{i}' for i in range(len(raw))}
    if not set(by_id) <= expected:
        raise SystemExit('Cached IDs do not match the raw dataset')
    ids = sorted(by_id, key=lambda x: int(x[3:]))
    if a.topology_grouped:
        splits, groups, targets = grouped_split(graphs, a.seed)
        cross = audit_cross_split_topology({name: [(gid, graphs[gid]) for gid in members]
                                            for name, members in splits.items()})
        if cross['match_count']:
            raise ValueError(f"Cross-split isomorphic topologies: {cross['matches']}")
    else:
        random.Random(a.seed).shuffle(ids)
        ntrain_pool = int(len(ids) * .8)
        ndev = int(ntrain_pool * .2)
        splits = {'dev': ids[:ndev], 'train': ids[ndev:ntrain_pool], 'test': ids[ntrain_pool:]}
    out.mkdir(parents=True, exist_ok=False)
    for split, members in splits.items():
        dest = out / f'model_higen_{split}_BFSDC_precompute'
        dest.mkdir()
        for i, gid in enumerate(members):
            shutil.copyfile(by_id[gid], dest / f'{split}_{i}.p')
    missing = sorted(expected - set(by_id), key=lambda x: int(x[3:]))
    audit = {'seed': a.seed, 'raw_count': len(raw), 'retained_count': len(ids),
             'missing_ids': missing, 'missing_reason': 'Not present in existing precomputed train/test cache; original filtering reason is unknown.',
             'splits': splits}
    if a.topology_grouped:
        audit.update({'split_policy': 'topology_grouped_v1',
                      'grouping_rule': 'undirected simple leaf topology; attributes ignored; node/edge count and WL prefilter followed by exact networkx.is_isomorphic',
                      'allocation_rule': 'seeded group shuffle, assign to greatest fractional remaining target; train/dev/test tie order',
                      'target_counts': targets, 'actual_counts': {k: len(v) for k, v in splits.items()},
                      'topology_groups': groups, 'cross_split_topology_audit': cross})
    (out / 'split_manifest.json').write_text(json.dumps(audit, indent=2) + '\n')
    print('Raw:', len(raw), 'retained:', len(ids), 'missing:', len(missing),
          'split sizes:', {k: len(v) for k, v in splits.items()})
    if a.topology_grouped:
        print('Topology groups:', len(groups), 'exact cross-split candidate checks:', cross['candidate_pairs_checked'],
              'matches:', cross['match_count'])


if __name__ == '__main__':
    main()
