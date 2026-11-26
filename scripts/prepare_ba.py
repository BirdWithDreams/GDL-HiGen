"""Bounded BA raw/SC0 preparation and preservation/partition auditing."""
import argparse
import json
from pathlib import Path
import shutil
import time

from easydict import EasyDict
import networkx as nx
import yaml

from utils.dataset.barabasi_albert import generate_barabasi_albert, load_barabasi_albert
from utils.dataset.synthetic_cache import prepare_cache
from utils.structural_metrics import validate_hierarchy, community_properties, binary_projection
from utils.hub_metrics import hub_summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--rebuild', action='store_true')
    parser.add_argument('--report-dir')
    args = parser.parse_args()
    config = EasyDict(yaml.safe_load(Path(args.config).read_text()))
    prepare_cache(config)
    config.dataset.is_overwrite_precompute = args.rebuild
    tick = time.perf_counter()
    dataset = load_barabasi_albert(config.dataset, 2, limit=args.limit)
    raw = generate_barabasi_albert(config.dataset.ba)
    communities = []
    for index, orders in enumerate(dataset):
        hg = orders[0]
        levels = hg.to_networkx(level='all', add_child_cluster=True)
        validate_hierarchy(levels)
        assert nx.is_isomorphic(raw[index], levels[-1])
        assert all(d['edge_weight'] == 1 for _,_,d in levels[-1].edges(data=True))
        groups = {}
        for node, data in levels[-1].nodes(data=True):
            groups.setdefault(int(data['part_id_of_node']), set()).add(node)
        groups = list(groups.values())
        communities.append({'sample_id': index, 'sc0_count': len(groups),
                            'sc0_largest': max(map(len,groups)),
                            'sc0_modularity': nx.community.modularity(levels[-1], groups, weight=None),
                            'greedy': community_properties(binary_projection(levels[-1]))})
    root = Path(config.dataset.data_path)
    manifest = json.loads((root/'manifest.json').read_text())
    splits = manifest['splits']
    assert sorted(sum(splits.values(), [])) == list(range(len(raw)))
    report = {'cache_id': config.dataset.cache_id, 'cache_path': str(root),
              'graphs_verified': len(dataset), 'source_count': len(raw),
              'split_counts': {k:len(v) for k,v in splits.items()},
              'all_leaves_isomorphic_and_unit_weight': True, 'all_hierarchies_consistent': True,
              'raw_communities': communities, 'source_hubs': hub_summary(raw),
              'seconds': time.perf_counter()-tick}
    if args.report_dir:
        destination = Path(args.report_dir)
        destination.mkdir(parents=True, exist_ok=True)
        (destination/'dataset-audit.json').write_text(json.dumps(report,indent=2)+'\n')
        shutil.copy(root/'manifest.json',destination/'manifest.json')
        shutil.copy(root/'last_preprocessing.json',destination/'preprocessing.json')
    print(json.dumps(report,indent=2))
