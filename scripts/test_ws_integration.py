"""Fast contracts for deterministic data/splits/caches and structural comparisons."""
import copy
from pathlib import Path
import unittest

import networkx as nx
import yaml
from easydict import EasyDict

from utils.dataset.watts_strogatz import generate_watts_strogatz, prepare_cache, split_indices
from utils.structural_metrics import (histogram_mmd, validate_hierarchy,
                                      binary_projection, compare_graph_sets)


class WattsStrogatzContracts(unittest.TestCase):
    def test_raw_graphs_and_distinct_seeds(self):
        all_seeds = []
        for name in ('p000', 'p010', 'p100'):
            config = EasyDict(yaml.safe_load(Path(f'configs/higen_ws_{name}.yaml').read_text()))
            graphs = generate_watts_strogatz(config.dataset.ws)
            repeated = generate_watts_strogatz(config.dataset.ws)
            self.assertEqual(len(graphs), 30)
            for graph, again in zip(graphs, repeated):
                self.assertEqual(set(graph.edges()), set(again.edges()))
                self.assertEqual(len(graph), 30)
                self.assertEqual(graph.number_of_edges(), 60)
                self.assertEqual(nx.number_of_selfloops(graph), 0)
                all_seeds.append(graph.graph['seed'])
        self.assertEqual(len(set(all_seeds)), 90)

    def test_disjoint_exhaustive_splits(self):
        splits = split_indices(30, .8, .1, 2026)
        self.assertEqual([len(splits[key]) for key in ('train', 'dev', 'test')], [24, 3, 3])
        combined = sum(splits.values(), [])
        self.assertEqual(sorted(combined), list(range(30)))
        self.assertEqual(splits, split_indices(30, .8, .1, 2026))
        self.assertNotEqual(splits, split_indices(30, .8, .1, 2027))

    def test_cache_identity_and_baseline(self):
        config = EasyDict(yaml.safe_load(Path('configs/higen_ws_p010.yaml').read_text()))
        smoke = yaml.safe_load(Path('configs/higen_smoke.yaml').read_text())
        self.assertEqual(config.model, smoke['model'])
        self.assertEqual(config.dataset.node_order, smoke['dataset']['node_order'])
        prepare_cache(config)
        original = config.dataset.cache_id
        prepare_cache(config)
        self.assertEqual(original, config.dataset.cache_id)
        for key, value in [('coarsening_seed', 5), ('split_seed', 5), ('node_order', 'BFS')]:
            changed = copy.deepcopy(config)
            changed.dataset[key] = value
            prepare_cache(changed)
            self.assertNotEqual(original, changed.dataset.cache_id)
        changed = copy.deepcopy(config)
        changed.dataset.ws.p = 1.
        prepare_cache(changed)
        self.assertNotEqual(original, changed.dataset.cache_id)

    def test_metrics_and_invalid_hierarchy(self):
        cycle, complete = nx.cycle_graph(10), nx.complete_graph(10)
        for metric in ('degree', 'clustering'):
            self.assertAlmostEqual(histogram_mmd([cycle], [cycle], metric), 0.)
            self.assertGreater(histogram_mmd([cycle], [complete], metric), 0.)
        with self.assertRaises(ValueError):
            histogram_mmd([cycle], [nx.Graph()], 'degree')
        with self.assertRaises(ValueError):
            validate_hierarchy([cycle])

    def test_binary_projection_and_analytic_mmd(self):
        import math
        weighted = nx.Graph()
        weighted.add_nodes_from(range(4))
        weighted.add_edge(0, 1, edge_weight=7.)
        weighted.add_edge(1, 2, edge_weight=0.)
        projected = binary_projection(weighted)
        self.assertEqual(set(projected), set(range(4)))
        self.assertEqual(set(projected.edges()), {(0, 1)})
        self.assertEqual(weighted[0][1]['edge_weight'], 7.)
        self.assertTrue(weighted.has_edge(1, 2))
        cycle, complete = nx.cycle_graph(10), nx.complete_graph(10)
        expected = 2 * (1 - math.exp(-.5))
        self.assertAlmostEqual(histogram_mmd([cycle], [complete], 'degree'), expected)
        self.assertAlmostEqual(histogram_mmd([cycle] * 3, [complete] * 2, 'degree'), expected)
        self.assertAlmostEqual(histogram_mmd([cycle, complete], [complete, cycle], 'degree'), 0.)
        comparison = compare_graph_sets([nx.cycle_graph(30)], [nx.cycle_graph(22)])
        self.assertEqual(comparison['node_count_wasserstein'], 8.)


if __name__ == '__main__':
    unittest.main()
