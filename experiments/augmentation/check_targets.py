"""Check held-out ordering changes reach the ordinary teacher-forced loader."""
import argparse
import json
import tempfile
from pathlib import Path

import torch
from utils.arg_helper import get_config
from utils.higen_data import HigenData
from experiments.augmentation.prepare_orderings import KINDS, SEEDS, digest


def different(first, second, key):
    for left_level, right_level in zip(first, second):
        for left, right in zip(left_level[:2], right_level[:2]):
            if len(left) != len(right):
                return True
            for a, b in zip(left, right):
                if not torch.equal(a[key], b[key]):
                    return True
    return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--baseline', type=Path, default=Path('data/confirmatory_split/enzyme'))
    p.add_argument('--config', default='configs/higen_Enz_confirmatory_bfsdc.yaml')
    p.add_argument('--limit', type=int, default=25)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists() or args.limit < 1:
        p.error('Output must be new and limit positive')
    torch.set_num_threads(1)
    folder = 'model_higen_dev_BFSDC_precompute'
    files = sorted((args.baseline / folder).glob('*.p'))[:args.limit]
    if not files:
        raise ValueError('No dev files')
    with tempfile.TemporaryDirectory(prefix='higen-order-targets-') as tmp:
        cfg = get_config(args.config, exp_dir=tmp, tag='check', gpu=-1)
        cfg.model.max_num_nodes = [125, 125]
        cfg.dataset.num_subgraph_batch = 100000
        base = HigenData(cfg, [str(p) for p in files], len(files), tag='dev')
        base_items = [base[i] for i in range(len(files))]
        records = {}
        for seed in SEEDS:
            for kind in KINDS:
                name = f'{kind}_{seed}'
                paths = [args.inputs / name / 'enzyme' / folder / f.name for f in files]
                dataset = HigenData(cfg, [str(p) for p in paths], len(paths), tag='dev')
                label_file = feature_file = None
                for i, (base_item, path) in enumerate(zip(base_items, paths)):
                    item = dataset[i]
                    if label_file is None and different(base_item, item, 'label'):
                        label_file = path.name
                    if feature_file is None and different(base_item, item, 'edge_feat'):
                        feature_file = path.name
                    if label_file and feature_file:
                        break
                if not label_file or not feature_file:
                    raise ValueError(f'{name}: no changed labels and features in first {len(files)} graphs')
                manifest = args.inputs / name / 'permutations.json'
                records[name] = {'changed_label_file': label_file, 'changed_feature_file': feature_file,
                                 'graphs_examined': i + 1, 'permutation_manifest_sha256': digest(manifest)}
    args.output.write_text(json.dumps({'scope': 'at least one changed dev example per arm; not universal coverage',
                                       'arms': records}, indent=2) + '\n')
    print(f'Checked loader targets and features in {len(records)} arms')


if __name__ == '__main__':
    main()
