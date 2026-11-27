"""Build a separate fixed-hierarchy within-community ENZYMES cache."""
import argparse
import json
import pickle
import shutil
import sys
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.within_community import permute_within_communities


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', default='data/paper_split/enzyme')
    p.add_argument('--output', required=True, help='New dataset parent directory (contains enzyme/)')
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--config', default='configs/higen_Enz_paper.yaml')
    a = p.parse_args()
    source = Path(a.source).resolve()
    output = Path(a.output).resolve()
    cfg = yaml.safe_load(Path(a.config).read_text())
    if cfg['dataset']['name'] != 'enzyme' or cfg['dataset']['node_order'] != 'BFSDC' or cfg['model']['node_order'] != 'BFSDC':
        p.error('Expected an ENZYMES BFSDC base configuration')
    if source == output or source in output.parents:
        p.error('Output must be outside the source dataset')
    output.mkdir(parents=True, exist_ok=False)
    dest = output / 'enzyme'
    dest.mkdir()
    shutil.copyfile(source / 'split_manifest.json', dest / 'split_manifest.json')
    records = {}
    prefix_counts = {}
    for split in ('train', 'dev', 'test'):
        zero_prefix = candidate_nodes = 0
        folder = f'model_higen_{split}_BFSDC_precompute'
        files = sorted((source / folder).glob('*.p'))
        if not files:
            raise ValueError(f'Missing source cache: {folder}')
        (dest / folder).mkdir()
        for path in files:
            with path.open('rb') as f:
                orders = pickle.load(f)
            if len(orders) != 1:
                raise ValueError('Expected one canonical ordering')
            old = orders[0]
            new, mapping = permute_within_communities(old, a.seed)
            old_leaf, new_leaf = old[-1], new[-1]
            old_adj, new_adj = old_leaf.adj(is_weighted=True), new_leaf.adj(is_weighted=True)
            if not torch.equal(old_adj, new_adj[mapping][:, mapping]):
                raise ValueError(f'Weighted graph changed: {path}')
            if old.n_levels != new.n_levels or old.num_leafedges != new.num_leafedges or old.sum_leafedges != new.sum_leafedges:
                raise ValueError(f'Hierarchy totals changed: {path}')
            if list(old_leaf.part_id_of_node) != [new_leaf.part_id_of_node[i] for i in mapping.tolist()]:
                raise ValueError(f'Community membership changed: {path}')
            if old[-2] is not None and not torch.equal(old[-2].adj(is_weighted=True), new[-2].adj(is_weighted=True)):
                raise ValueError(f'Parent graph changed: {path}')
            records[str(old_leaf.id)] = mapping.tolist()
            for part in new_leaf.part_ls:
                adj = part.adj(is_weighted=True)
                for i in range(1, part.num_nodes):
                    candidate_nodes += 1
                    zero_prefix += int(not bool(torch.any(adj[i, :i])))
            with (dest / folder / path.name).open('wb') as f:
                pickle.dump([new], f)
        prefix_counts[split] = {'zero_previous_neighbor': zero_prefix, 'noninitial_nodes': candidate_nodes}
    (output / 'permutations.json').write_text(json.dumps({'method': 'within_community', 'seed': a.seed, 'old_to_new': records, 'prefix_counts': prefix_counts}, indent=2))
    cfg['dataset']['data_path'] = str(output) + '/'
    cfg['dataset']['is_overwrite_precompute'] = False
    (output / 'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f'Prepared and checked {len(records)} graphs in {output}')
    if cfg['model'].get('is_connected_graph') and any(x['zero_previous_neighbor'] for x in prefix_counts.values()):
        print('WARNING: connected-graph training skips zero-previous-neighbor samples; inspect prefix_counts before experiments.', file=sys.stderr)


if __name__ == '__main__':
    main()
