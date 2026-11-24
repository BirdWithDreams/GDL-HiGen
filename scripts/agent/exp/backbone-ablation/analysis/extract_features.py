"""Per-graph feature table for reference graphs, server-saved generations and local samples.

Usage (repository root):
  python scripts/agent/exp/backbone-ablation/analysis/extract_features.py --analysis exp/ablation_backbone/analysis-20261122

Reads
  <analysis>/piz/<arm>/evaluations/step_*/generated_graphs.pickle.xz   (training-time evaluations, 3 seeds x 40)
  <analysis>/local/<arm>/step_*/{samples,fixed}-<sampler>.pickle.xz       (generate_local.py)
  data/paper_candidates (train 128 / validation 32 / test 40, the split the models were trained on)
Writes <analysis>/features/{reference,server,local}.pkl: lists of dicts (describe() + provenance +
memorisation fields). Memorisation fields:
  iso_train / iso_heldout    index of an isomorphic training / held-out graph, or None
  nn_train / nn_test / nn_val  max cosine similarity of hashed WL histograms to that set
  nn_train_same_size         max similarity to training graphs with the same node count
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import glob
import lzma
from pathlib import Path
import pickle
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from graph_analysis import describe, find_isomorphic, isomorphism_index, simple, wl_vector  # noqa: E402

REF = {}


def load_reference(data):
    ref = {}
    for split, tag in (('train', 'train'), ('validation', 'dev'), ('test', 'test')):
        files = sorted(glob.glob(f'{data}/SBM/model_higen_{tag}_BFSDC_precompute/*.p'),
                       key=lambda p: int(Path(p).stem.rsplit('_', 1)[1]))
        ref[split] = []
        for f in files:
            hg = pickle.load(open(f, 'rb'))[0]
            coarse, leaf = hg.to_networkx(level='all')
            ref[split].append({'coarse': coarse, 'leaf': leaf, 'id': hg.leaf_graph().id, 'file': f})
    return ref


def init(reference):
    REF.update(reference)
    REF['simple'] = {s: [simple(x['leaf']) for x in v] for s, v in reference.items() if s in ('train', 'validation', 'test')}
    REF['buckets'] = {s: isomorphism_index(v) for s, v in REF['simple'].items()}
    REF['wl'] = {s: np.stack([wl_vector(g) for g in v]) for s, v in REF['simple'].items()}
    REF['train_nodes'] = np.array([g.number_of_nodes() for g in REF['simple']['train']])


def analyse(item):
    row = describe(item['coarse'], item['leaf'])
    row.update({k: v for k, v in item.items() if k not in ('coarse', 'leaf')})
    g = simple(item['leaf'])
    row['iso_train'] = find_isomorphic(g, REF['simple']['train'], REF['buckets']['train'])
    held = find_isomorphic(g, REF['simple']['validation'], REF['buckets']['validation'])
    held = held if held is not None else find_isomorphic(g, REF['simple']['test'], REF['buckets']['test'])
    row['iso_heldout'] = held
    v = wl_vector(g)
    sims = {s: REF['wl'][s] @ v for s in ('train', 'validation', 'test')}
    row['nn_train'], row['nn_val'], row['nn_test'] = (float(sims[s].max()) for s in ('train', 'validation', 'test'))
    row['nn_train_index'] = int(sims['train'].argmax())
    same = REF['train_nodes'] == g.number_of_nodes()
    row['nn_train_same_size'] = float(sims['train'][same].max()) if same.any() else float('nan')
    row['wl'] = v.astype(np.float32)
    return row


def run(items, reference, workers):
    with ProcessPoolExecutor(workers, initializer=init, initargs=(reference,)) as pool:
        return list(pool.map(analyse, items, chunksize=8))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--analysis', type=Path, required=True)
    parser.add_argument('--data', default='data/paper_candidates')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--only', choices=['reference', 'server', 'local'], nargs='+',
                        default=['reference', 'server', 'local'])
    args = parser.parse_args()
    out = args.analysis / 'features'
    out.mkdir(exist_ok=True)
    reference = load_reference(args.data)
    plain = {s: [{'coarse': x['coarse'], 'leaf': x['leaf']} for x in v] for s, v in reference.items()}

    if 'reference' in args.only:
        items = [{'coarse': x['coarse'], 'leaf': x['leaf'], 'source': 'reference', 'split': s, 'index': i, 'id': x['id']}
                 for s, v in reference.items() for i, x in enumerate(v)]
        rows = run(items, plain, args.workers)
        pickle.dump(rows, open(out / 'reference.pkl', 'wb'))
        print('REFERENCE', len(rows), flush=True)

    if 'server' in args.only:
        items = []
        for path in sorted(args.analysis.glob('piz/*/evaluations/step_*/generated_graphs.pickle.xz')):
            arm, step = path.parts[-4], int(path.parts[-2].split('_')[1])
            with lzma.open(path) as handle:
                hierarchies = pickle.load(handle)
            per_seed = len(hierarchies) // 3
            for i, (coarse, leaf) in enumerate(hierarchies):
                items.append({'coarse': coarse, 'leaf': leaf, 'source': 'server', 'arm': arm, 'step': step,
                              'sampler': 'released', 'seed': (1234, 2345, 3456)[i // per_seed], 'index': i})
        rows = run(items, plain, args.workers)
        pickle.dump(rows, open(out / 'server.pkl', 'wb'))
        print('SERVER', len(rows), flush=True)

    if 'local' in args.only:
        items = []
        for path in sorted(args.analysis.glob('local/*/step_*/*.pickle.xz')):
            arm, step = path.parts[-3], int(path.parts[-2].split('_')[1])
            kind, sampler = path.name.split('.')[0].split('-')
            with lzma.open(path) as handle:
                for s in pickle.load(handle):
                    items.append({**s, 'source': 'local', 'kind': kind, 'arm': arm, 'step': step, 'sampler': sampler})
        rows = run(items, plain, args.workers)
        pickle.dump(rows, open(out / 'local.pkl', 'wb'))
        print('LOCAL', len(rows), flush=True)


if __name__ == '__main__':
    main()
