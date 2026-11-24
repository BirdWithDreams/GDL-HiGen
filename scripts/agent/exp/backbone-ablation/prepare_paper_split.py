"""Rebuild the authors' released SBM split from our BFSDC hierarchies (docs/ablation-backbone/PROTOCOL.md).

The released SBM cache (data/SBM, DFS order only) uses the unshuffled 80/20 split of the 200 SPECTRE
graphs: train = sbm0..sbm159, validation = sbm0..sbm39 (a subset of train, as in the released runner
without shuffling: graphs_dev = graphs[:num_dev]), test = sbm160..sbm199. The paper (Section 5,
Appendix D) states only a random 80/20 train/test split with 20% of training used for validation, and
publishes no IDs; the released cache is therefore the only concrete paper split.

This script copies byte-identical BFSDC hierarchy files from an existing 200-graph collection (the same
files the local-split ablation used) into that membership, so only the split differs. With --author it
also checks that the membership equals the released cache and that every graph has the same leaf
topology (self-loops removed) as the authors' graph with the same ID.

Usage (repository root):
  python scripts/agent/exp/backbone-ablation/prepare_paper_split.py --source data/paper_candidates \
      --author data --output data/paper-split-v1
"""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import sys

import networkx as nx

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

MEMBERSHIP = {'train': [f'sbm{i}' for i in range(160)],
              'dev': [f'sbm{i}' for i in range(40)],
              'test': [f'sbm{i}' for i in range(160, 200)]}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def leaf_id(path):
    with open(path, 'rb') as handle:
        return pickle.load(handle)[0].leaf_graph().id


def leaf_graph(path):
    with open(path, 'rb') as handle:
        graph = nx.Graph(pickle.load(handle)[0].to_networkx(level='all')[-1])
    graph.remove_edges_from(list(nx.selfloop_edges(graph)))
    return graph


def collection(root, order):
    files = {}
    for split in ('train', 'dev', 'test'):
        for path in sorted((root / 'SBM' / f'model_higen_{split}_{order}_precompute').glob('*.p')):
            files.setdefault(split, []).append(path)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--author', type=Path)
    args = parser.parse_args()

    by_id = {}
    for split, paths in collection(args.source, 'BFSDC').items():
        for path in paths:
            identity = leaf_id(path)
            assert identity not in by_id, ('Duplicate graph ID in source', identity)
            by_id[identity] = path
    assert sorted(by_id) == sorted(f'sbm{i}' for i in range(200)), 'Source must hold sbm0..sbm199 once each'

    checks = {}
    if args.author:
        author = collection(args.author, 'DFS')
        for split, ids in MEMBERSHIP.items():
            released = sorted(leaf_id(p) for p in author[split])
            assert released == sorted(ids), ('Released membership differs', split)
        checked = 0
        for path in author['train'] + author['test']:
            identity = leaf_id(path)
            ours, theirs = leaf_graph(by_id[identity]), leaf_graph(path)
            assert (ours.number_of_nodes(), ours.number_of_edges()) == (theirs.number_of_nodes(), theirs.number_of_edges()), identity
            assert nx.is_isomorphic(ours, theirs), ('Leaf topology differs from the released graph', identity)
            checked += 1
        checks = {'released_membership_matches': True, 'isomorphic_leaf_graphs_checked': checked}
        print('AUTHOR_SPLIT_VERIFIED', checks, flush=True)

    args.output.mkdir(parents=True, exist_ok=False)
    files = {}
    for split, ids in MEMBERSHIP.items():
        folder = args.output / 'SBM' / f'model_higen_{split}_BFSDC_precompute'
        folder.mkdir(parents=True)
        for index, identity in enumerate(ids):
            destination = folder / f'{split}_{index}.p'
            shutil.copy2(by_id[identity], destination)
            assert digest(destination) == digest(by_id[identity])
            files[str(destination.relative_to(args.output)).replace('\\', '/')] = {
                'id': identity, 'sha256': digest(destination),
                'source': str(by_id[identity].relative_to(args.source)).replace('\\', '/')}
    train, dev, test = (set(MEMBERSHIP[s]) for s in ('train', 'dev', 'test'))
    assert dev <= train and not (train & test)
    manifest = {'kind': 'authors released SBM split membership, local BFSDC hierarchies',
                'membership': MEMBERSHIP, 'sizes': {s: len(v) for s, v in MEMBERSHIP.items()},
                'validation_overlaps_train': True, 'train_test_disjoint': True,
                'source': str(args.source), 'author_checks': checks, 'files': files}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('PREPARED', args.output, manifest['sizes'], flush=True)


if __name__ == '__main__':
    main()
