"""Design and diversity checks; no expensive coarsening or model training."""
import copy
import json
from pathlib import Path
import unittest

from easydict import EasyDict
import networkx as nx
import yaml

from utils.dataset.watts_strogatz import prepare_cache, split_indices, generate_watts_strogatz
from utils.graph_diversity import structural_diversity


class MultiSeedContracts(unittest.TestCase):
    def test_protocol(self):
        protocol = json.loads(Path('reports/ws-multiseed-2026-11-13/protocol.json').read_text())
        configs = [EasyDict(yaml.safe_load(Path(r['config']).read_text())) for r in protocol['runs']]
        self.assertEqual(len({c.seed for c in configs}), 9)
        self.assertEqual(len({c.test.sampling_seed for c in configs}), 9)
        reference = yaml.safe_load(Path('configs/ws_preliminary/higen_ws_p010.yaml').read_text())
        cache_ids = {}
        for cfg in configs:
            self.assertEqual(cfg.model, reference['model'])
            self.assertEqual(cfg.train.max_epoch, 30)
            self.assertEqual(cfg.test.num_test_gen, 60)
            self.assertEqual(cfg.test.batch_size, 1)
            splits = split_indices(120, cfg.dataset.train_ratio, cfg.dataset.dev_ratio, cfg.dataset.split_seed)
            self.assertEqual(list(map(len, splits.values())), [84, 12, 24])
            self.assertEqual(sorted(sum(splits.values(), [])), list(range(120)))
            prepare_cache(cfg)
            cache_ids.setdefault(cfg.dataset.name, set()).add(cfg.dataset.cache_id)
        self.assertEqual(len(cache_ids), 3)
        self.assertTrue(all(len(values) == 1 for values in cache_ids.values()))
        self.assertEqual(len(set.union(*cache_ids.values())), 3)

    def test_exact_topology_diversity(self):
        path = nx.path_graph(5)
        renamed = nx.relabel_nodes(path, {0: 2, 1: 1, 2: 0, 3: 3, 4: 4})
        star = nx.star_graph(4)
        for graph in (path, renamed, star):
            nx.set_edge_attributes(graph, 1., 'edge_weight')
        weighted = copy.deepcopy(path)
        weighted[0][1]['edge_weight'] = 3.
        result = structural_diversity([path, renamed, star, weighted])
        self.assertEqual(result['exact_binary_isomorphism_classes'], 2)
        self.assertEqual(result['binary_isomorphism_class_sizes'], [3, 1])
        self.assertEqual(result['unique_labeled_weighted'], 4)
        self.assertEqual(result['unique_labeled_binary'], 3)

    def test_cohort_seeds_and_preservation(self):
        seen = []
        for p, base in [(0., 141000), (.1, 142000), (1., 143000)]:
            graphs = generate_watts_strogatz(dict(n=30, k=4, p=p, num_graphs=120, seed=base))
            self.assertEqual(len(graphs), 120)
            self.assertTrue(all(len(g) == 30 and g.number_of_edges() == 60 for g in graphs))
            seen.extend(g.graph['seed'] for g in graphs)
        self.assertEqual(len(set(seen)), 360)


if __name__ == '__main__':
    unittest.main()
