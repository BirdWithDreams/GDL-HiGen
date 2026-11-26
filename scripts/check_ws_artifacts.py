"""Audit all WS integration caches/splits and rebuild two HGs to check determinism."""
import json
from pathlib import Path
import pickle
import time

from easydict import EasyDict
import networkx as nx
import numpy as np
import yaml

from utils.dataset.watts_strogatz import prepare_cache, load_watts_strogatz
from utils.structural_metrics import validate_hierarchy


if __name__ == '__main__':
    started = time.perf_counter()
    config = EasyDict(yaml.safe_load(Path('configs/higen_ws_p010.yaml').read_text()))
    prepare_cache(config)
    root = Path(config.dataset.data_path)
    manifest = json.loads((root / 'manifest.json').read_text())
    with (root / 'raw_graphs.pickle').open('rb') as stream:
        raw = pickle.load(stream)
    signature = lambda hg: [nx.to_numpy_array(hg.to_networkx(level=level), weight='edge_weight')
                            for level in (0, 1)]
    before = []
    for index, graph in enumerate(raw):
        with (root / f'hierarchy_{index:04d}_BFSDC.pickle').open('rb') as stream:
            hg = pickle.load(stream)
        assert len(hg) == 2 and all(g is not None for g in hg)
        leaf = hg.to_networkx(level='leaf')
        assert len(leaf) == 30 and leaf.number_of_edges() == 60
        assert nx.is_isomorphic(graph, leaf)
        assert all(data['edge_weight'] == 1 for _, _, data in leaf.edges(data=True))
        validate_hierarchy(hg.to_networkx(level='all', add_child_cluster=True))
        before.append(signature(hg))
    for split, ids in manifest['splits'].items():
        path = root / config.dataset.name / f'model_higen_{split}_BFSDC_precompute'
        files = sorted(path.glob(f'{split}_*.p'), key=lambda p: int(p.stem.split('_')[-1]))
        assert len(files) == len(ids)
        for file, index in zip(files, ids):
            with file.open('rb') as stream:
                hg = pickle.load(stream)[0]
            assert hg.hg_name == f'{config.dataset.name}_{index:04d}'
    path = root / 'hierarchy_0000_BFSDC.pickle'
    old_mtime = path.stat().st_mtime_ns
    config.dataset.is_overwrite_precompute = False
    reused = load_watts_strogatz(config.dataset, 2, limit=2)
    assert path.stat().st_mtime_ns == old_mtime
    config.dataset.is_overwrite_precompute = True
    rebuilt = load_watts_strogatz(config.dataset, 2, limit=2)
    assert path.stat().st_mtime_ns != old_mtime
    for index in range(2):
        for expected, actual in zip(before[index], signature(rebuilt[index][0])):
            assert np.array_equal(expected, actual)
        for expected, actual in zip(before[index], signature(reused[index][0])):
            assert np.array_equal(expected, actual)
    print(json.dumps({'all_30_leaf_graphs_isomorphic_to_raw': True,
                      'all_30_preprocessed_hierarchies_have_consistent_weights': True,
                      'stored_split_ids_match_manifest': True,
                      'cache_reuse_does_not_rewrite_hierarchy': True,
                      'forced_rebuild_rewrites_hierarchy': True,
                      'two_fresh_SC0_rebuilds_match_original': True,
                      'seconds': time.perf_counter() - started}, indent=2))
