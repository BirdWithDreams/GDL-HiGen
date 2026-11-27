"""Independently audit saved topology-grouped caches and their ordering arms."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path
import sys

import networkx as nx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def graph_key(graph):
    if graph.is_directed() or graph.is_multigraph():
        raise ValueError('Expected undirected simple graph')
    return (graph.number_of_nodes(), graph.number_of_edges(), tuple(sorted(dict(graph.degree()).values())))


def cross_split(splits):
    """Use degree sequences, then exact VF2; do not use the split's WL filter."""
    matches, candidates, possible = [], 0, 0
    keys = {split: {gid: graph_key(graph) for gid, graph in graphs.items()}
            for split, graphs in splits.items()}
    for first, second in (('train', 'dev'), ('train', 'test'), ('dev', 'test')):
        for id_a, graph_a in splits[first].items():
            for id_b, graph_b in splits[second].items():
                possible += 1
                if keys[first][id_a] != keys[second][id_b]:
                    continue
                candidates += 1
                if nx.is_isomorphic(graph_a, graph_b):
                    matches.append([first, id_a, second, id_b])
    return {'possible_pairs': possible, 'exact_isomorphism_calls': candidates,
            'matches': matches, 'method': 'node and edge counts plus sorted degree sequence; exact NetworkX isomorphism for every candidate; attributes ignored'}


def load_cache(cache):
    manifest_path = cache / 'split_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('split_policy') != 'topology_grouped_v1':
        raise ValueError(f'Not a topology-grouped manifest: {manifest_path}')
    all_graphs, inventory, ids_seen = {}, {}, set()
    for split in ('train', 'dev', 'test'):
        directory = cache / f'model_higen_{split}_BFSDC_precompute'
        files = sorted(directory.glob('*.p'))
        if not files:
            raise ValueError(f'Missing cache files: {directory}')
        graphs = {}
        for path in files:
            with path.open('rb') as f:
                orders = pickle.load(f)
            if len(orders) != 1:
                raise ValueError(f'Expected one graph ordering: {path}')
            gid = str(orders[0][-1].id)
            if gid in ids_seen:
                raise ValueError(f'Duplicate graph ID: {gid}')
            ids_seen.add(gid)
            graphs[gid] = orders[0].to_networkx(level='leaf', add_node_parts=True, add_child_cluster=True)
            inventory[str(path.relative_to(cache))] = digest(path)
        if set(graphs) != set(manifest['splits'][split]) or len(graphs) != len(manifest['splits'][split]):
            raise ValueError(f'{cache}: {split} IDs differ from manifest')
        all_graphs[split] = graphs
    inventory_json = json.dumps(inventory, sort_keys=True, separators=(',', ':')).encode()
    return manifest, all_graphs, {'manifest_sha256': digest(manifest_path),
                                   'cache_inventory_sha256': hashlib.sha256(inventory_json).hexdigest(),
                                   'cache_file_count': len(inventory),
                                   'counts': {k: len(v) for k, v in all_graphs.items()}}


def check_source_copies(cache, source):
    originals = {}
    for split in ('train', 'test'):
        for path in (source / f'model_higen_{split}_BFSDC_precompute').glob('*.p'):
            with path.open('rb') as f:
                graph = pickle.load(f)
            gid = str(graph[0][-1].id)
            if gid in originals:
                raise ValueError(f'Duplicate original ID: {gid}')
            originals[gid] = digest(path)
    checked = 0
    for split in ('train', 'dev', 'test'):
        for path in (cache / f'model_higen_{split}_BFSDC_precompute').glob('*.p'):
            with path.open('rb') as f:
                graph = pickle.load(f)
            gid = str(graph[0][-1].id)
            if originals.get(gid) != digest(path):
                raise ValueError(f'Copied cache differs from source for {gid}')
            checked += 1
    if checked != len(originals):
        raise ValueError('Copied graph count differs from source')
    return checked


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', type=Path, required=True, help='Dataset directory containing split_manifest.json')
    p.add_argument('--source', type=Path, required=True, help='Original train/test cache directory')
    p.add_argument('--arm', action='append', default=[], help='label=dataset directory; repeat for each ordering arm')
    p.add_argument('--output', type=Path, required=True, help='New JSON output file')
    args = p.parse_args()
    if args.output.exists():
        p.error('Output already exists')
    manifest, base_graphs, base_record = load_cache(args.baseline)
    base_record['path'] = str(args.baseline.resolve())
    base_record['source_copies_checked'] = check_source_copies(args.baseline, args.source)
    base_record['cross_split'] = cross_split(base_graphs)
    if base_record['cross_split']['matches']:
        raise ValueError('Baseline contains cross-split isomorphic graphs')
    result = {'baseline': base_record, 'arms': {}, 'split_seed': manifest['seed'],
              'source': str(args.source.resolve()), 'attributes_used': False}
    for spec in args.arm:
        if '=' not in spec:
            p.error('Each --arm must be label=path')
        label, path_text = spec.split('=', 1)
        if not label or label in result['arms']:
            p.error('Arm labels must be nonempty and unique')
        path = Path(path_text)
        arm_manifest, graphs, record = load_cache(path)
        if arm_manifest['splits'] != manifest['splits'] or record['manifest_sha256'] != base_record['manifest_sha256']:
            raise ValueError(f'{label}: split manifest differs from baseline')
        same_id_checks = 0
        for split in ('train', 'dev', 'test'):
            if set(graphs[split]) != set(base_graphs[split]):
                raise ValueError(f'{label}: split membership mismatch in {split}')
            for gid, graph in graphs[split].items():
                if not nx.is_isomorphic(graph, base_graphs[split][gid]):
                    raise ValueError(f'{label}: graph topology changed for {gid}')
                same_id_checks += 1
        record.update({'path': str(path.resolve()), 'same_id_isomorphism_checks': same_id_checks,
                       'cross_split': cross_split(graphs)})
        if record['cross_split']['matches']:
            raise ValueError(f'{label}: cross-split isomorphic graphs')
        perm_file = path.parent / 'permutations.json'
        if perm_file.exists():
            permutations = json.loads(perm_file.read_text())
            expected_ids = {gid for members in manifest['splits'].values() for gid in members}
            if set(permutations['old_to_new']) != expected_ids:
                raise ValueError(f'{label}: permutation manifest IDs differ')
            record['permutation_seed'] = permutations['seed']
            record['permutation_manifest_sha256'] = digest(perm_file)
        result['arms'][label] = record
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as out:
        json.dump(result, out, indent=2)
        out.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
