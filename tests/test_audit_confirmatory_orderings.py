import unittest

import networkx as nx

from scripts.audit_confirmatory_orderings import cross_split


class ConfirmatoryAuditTests(unittest.TestCase):
    def test_degree_prefilter_and_exact_isomorphism(self):
        cycle = nx.cycle_graph(6)
        relabelled = nx.relabel_nodes(cycle, {i: i + 10 for i in cycle})
        triangles = nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(3))
        result = cross_split({'train': {'cycle': cycle},
                              'dev': {'relabelled': relabelled},
                              'test': {'triangles': triangles}})
        self.assertEqual(result['possible_pairs'], 3)
        self.assertEqual(result['exact_isomorphism_calls'], 3)
        self.assertEqual(result['matches'], [['train', 'cycle', 'dev', 'relabelled']])

    def test_rejects_directed_graph(self):
        with self.assertRaisesRegex(ValueError, 'undirected simple'):
            cross_split({'train': {'directed': nx.DiGraph([(0, 1)])}, 'dev': {}, 'test': {}})


if __name__ == '__main__':
    unittest.main()
