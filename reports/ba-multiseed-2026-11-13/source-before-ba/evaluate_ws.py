"""Validate all generated HGs and compare topology to disjoint held-out raw WS samples."""
import argparse
import json
import lzma
from pathlib import Path
import pickle
import time

import yaml
from easydict import EasyDict

from utils.dataset.watts_strogatz import prepare_cache, graph_properties
from utils.structural_metrics import (validate_hierarchy, binary_projection,
                                      compare_graph_sets, community_properties)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--generated', required=True)
    parser.add_argument('--split', choices=['dev', 'test'], default='test')
    args = parser.parse_args()
    started = time.perf_counter()
    config = EasyDict(yaml.safe_load(Path(args.config).read_text()))
    prepare_cache(config)
    root = Path(config.dataset.data_path)
    manifest = json.loads((root / 'manifest.json').read_text())
    with (root / 'raw_graphs.pickle').open('rb') as stream:
        raw = pickle.load(stream)
    with lzma.open(args.generated, 'rb') as stream:
        generated = pickle.load(stream)
    validity = []
    for index, levels in enumerate(generated):
        try:
            properties = validate_hierarchy(levels)
            validity.append({'sample_id': index, 'valid': True, 'properties': properties})
        except ValueError as error:
            validity.append({'sample_id': index, 'valid': False, 'error': str(error)})
    reference = [raw[i] for i in manifest['splits'][args.split]]
    leaves = [levels[-1] for levels in generated]
    comparisons = compare_graph_sets(reference, leaves)
    report = {
        'cache_id': config.dataset.cache_id, 'split': args.split,
        'reference_ids': manifest['splits'][args.split],
        'reference_count': len(reference), 'generated_count': len(leaves),
        'convention': 'Binary projection of strictly positive edge weights, all nodes retained; weighted artifacts unchanged. '
                      'Biased MMD squared with Gaussian TV kernel, sigma=1; clustering bins=100 on [0,1]. '
                      'All reference and generated graphs included, no size matching or filtering.',
        **comparisons,
        'validity': validity, 'valid_count': sum(item['valid'] for item in validity),
        'generated': [dict(graph_properties(binary_projection(g)),
                           **community_properties(binary_projection(g))) for g in leaves],
        'reference': [dict(graph_properties(binary_projection(g)),
                           **community_properties(binary_projection(g))) for g in reference],
        'seconds': time.perf_counter() - started,
    }
    print(json.dumps(report, indent=2))
