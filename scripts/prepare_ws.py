"""Prepare only raw WS data or a bounded number of actual SC0 hierarchies."""
import argparse
import json
from pathlib import Path
import time

from easydict import EasyDict
import networkx as nx
import yaml

from utils.dataset.watts_strogatz import prepare_cache, load_watts_strogatz, generate_watts_strogatz


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-c', '--config', required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--raw-only', action='store_true')
    parser.add_argument('--rebuild', action='store_true')
    args = parser.parse_args()
    config = EasyDict(yaml.safe_load(Path(args.config).read_text()))
    prepare_cache(config)
    config.dataset.is_overwrite_precompute = args.rebuild
    started = time.perf_counter()
    result = load_watts_strogatz(config.dataset, config.dataset.num_levels,
                                limit=args.limit, raw_only=args.raw_only)
    if not args.raw_only:
        originals = generate_watts_strogatz(config.dataset.ws)
        for i, orderings in enumerate(result):
            for hg in orderings:
                assert len(hg) == 2 and all(level is not None for level in hg)
                leaf = hg.to_networkx(level='leaf')
                assert nx.is_isomorphic(leaf, originals[i]), i
    print(json.dumps({'cache_path': config.dataset.data_path, 'raw_only': args.raw_only,
                      'processed': len(result), 'seconds': time.perf_counter() - started}, indent=2))
