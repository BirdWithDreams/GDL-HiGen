"""Prepare/audit all three fixed expanded cohorts without fitting any model."""
import json
from pathlib import Path
import pickle
import shutil
import time

from easydict import EasyDict
import networkx as nx
import numpy as np
import yaml

from utils.dataset.watts_strogatz import prepare_cache, load_watts_strogatz, generate_watts_strogatz
from utils.structural_metrics import validate_hierarchy, binary_projection, community_properties


ROOT = Path('reports/ws-multiseed-2026-11-13')


if __name__ == '__main__':
    protocol = json.loads((ROOT / 'protocol.json').read_text())
    results = {}
    for label in ('p000', 'p010', 'p100'):
        cfg = EasyDict(yaml.safe_load(Path(next(r['config'] for r in protocol['runs'] if r['condition'] == label)).read_text()))
        prepare_cache(cfg)
        started = time.perf_counter()
        dataset = load_watts_strogatz(cfg.dataset, 2)
        raw = generate_watts_strogatz(cfg.dataset.ws)
        assert len(dataset) == len(raw) == 120
        cache = Path(cfg.dataset.data_path)
        manifest = json.loads((cache / 'manifest.json').read_text())
        assert [len(manifest['splits'][key]) for key in ('train', 'dev', 'test')] == [84, 12, 24]
        assert sorted(sum(manifest['splits'].values(), [])) == list(range(120))
        communities = []
        for index, (orders, original) in enumerate(zip(dataset, raw)):
            assert len(orders) == 1
            hg = orders[0]
            levels = hg.to_networkx(level='all', add_child_cluster=True)
            validate_hierarchy(levels)
            leaf = levels[-1]
            assert len(leaf) == 30 and leaf.number_of_edges() == 60
            assert nx.is_isomorphic(leaf, original)
            assert all(d['edge_weight'] == 1 for _, _, d in leaf.edges(data=True))
            groups = {}
            for node, attributes in leaf.nodes(data=True):
                groups.setdefault(int(attributes['part_id_of_node']), set()).add(node)
            groups = list(groups.values())
            communities.append({'sample_id': index, 'sc0_count': len(groups),
                                'sc0_largest': max(map(len, groups)),
                                'sc0_modularity': nx.community.modularity(leaf, groups, weight=None),
                                'greedy': community_properties(binary_projection(leaf))})
        # All training seeds must identify the very same data/cache.
        for run in [r for r in protocol['runs'] if r['condition'] == label]:
            other = EasyDict(yaml.safe_load(Path(run['config']).read_text()))
            prepare_cache(other)
            assert other.dataset.cache_id == cfg.dataset.cache_id
        results[label] = {'cache_id': cfg.dataset.cache_id, 'cache_path': str(cache),
                          'seconds': time.perf_counter() - started,
                          'all_120_preserved_and_valid': True, 'split_counts': [84, 12, 24],
                          'raw_communities': communities}
        shutil.copy(cache / 'manifest.json', ROOT / f'{label}-manifest.json')
        shutil.copy(cache / 'last_preprocessing.json', ROOT / f'{label}-preprocessing.json')
        (ROOT / 'dataset-audit.json').write_text(json.dumps(results, indent=2) + '\n')
        print(label, '120 samples prepared and audited', round(results[label]['seconds'], 2), 'seconds', flush=True)
