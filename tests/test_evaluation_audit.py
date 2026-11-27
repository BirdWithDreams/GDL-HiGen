import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import networkx as nx
import numpy as np
np.float = float
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from evaluation_audit import (audit_generated, audit_splits, evaluation_settings, score_graphs,
                              group_topologies, audit_cross_split_topology)
from prepare_enzyme_split import grouped_split


class Leaf:
    def __init__(self, identity):
        self.id = identity


class Hierarchy:
    def __init__(self, identity):
        self.leaf = Leaf(identity)
    def __getitem__(self, index):
        return self.leaf
    def to_networkx(self, **kwargs):
        return nx.path_graph(2)


def item(identity):
    return [Hierarchy(identity)]


class AuditTests(unittest.TestCase):
    def test_topology_grouping_and_cross_split_checks(self):
        a = nx.path_graph(4)
        b = nx.relabel_nodes(a, {0: 9, 1: 8, 2: 7, 3: 6})
        a.nodes[0]['label'] = 'x'
        b.nodes[9]['label'] = 'different'
        graphs = {'a': a, 'b': b, 'c': nx.cycle_graph(4),
                  'd': nx.path_graph(5), 'e': nx.complete_graph(4), 'f': nx.star_graph(4),
                  'g': nx.path_graph(6), 'h': nx.cycle_graph(7)}
        groups = group_topologies(graphs)
        self.assertIn(['a', 'b'], groups)
        first = grouped_split(graphs, 1234)
        self.assertEqual(first, grouped_split(dict(reversed(list(graphs.items()))), 1234))
        splits = {name: [(gid, graphs[gid]) for gid in ids] for name, ids in first[0].items()}
        self.assertEqual(audit_cross_split_topology(splits)['match_count'], 0)
        splits = {'train': [('a', a)], 'dev': [('b', b)], 'test': [('c', graphs['c'])]}
        self.assertEqual(audit_cross_split_topology(splits)['match_count'], 1)

    def test_wl_collision_is_not_treated_as_isomorphism(self):
        graphs = {'cycle': nx.cycle_graph(6), 'triangles': nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(3))}
        with patch('evaluation_audit.topology_key', return_value=(6, 6, 'collision')):
            self.assertEqual(len(group_topologies(graphs)), 2)
            result = audit_cross_split_topology({'train': [('cycle', graphs['cycle'])],
                                                 'dev': [('triangles', graphs['triangles'])], 'test': []})
        self.assertEqual(result['candidate_pairs_checked'], 1)
        self.assertEqual(result['match_count'], 0)

    def test_grouped_manifest_rejects_cross_split_topology(self):
        splits = {'train': [item('a')], 'dev': [item('b')], 'test': [item('c')]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'manifest.json'
            path.write_text(json.dumps({'split_policy': 'topology_grouped_v1',
                                        'splits': {'train': ['a'], 'dev': ['b'], 'test': ['c']}}))
            with self.assertRaisesRegex(ValueError, 'Cross-split isomorphic'):
                audit_splits(splits, path)

    def test_connectivity_setting_changes_comparison(self):
        config = {'test': {'num_test_gen': 1, 'batch_size': 1, 'is_test_ER': False},
                  'model': {'gen_completion': 'NumEdges_None', 'is_connected_graph': False},
                  'dataset': {'num_levels': 2}}
        disconnected = evaluation_settings(config)
        config['model']['is_connected_graph'] = True
        connected = evaluation_settings(config)
        self.assertFalse(disconnected['is_connected_graph'])
        self.assertTrue(connected['is_connected_graph'])
        self.assertNotEqual(disconnected, connected)

    def test_split_checks_actual_ids_and_manifest(self):
        splits = {'train': [item('a')], 'dev': [item('b')], 'test': [item('c')]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'manifest.json'
            path.write_text(json.dumps({'splits': {'train': ['a'], 'dev': ['b'], 'test': ['c']}}))
            self.assertEqual(audit_splits(splits, path)['counts']['train'], 1)
            splits['dev'] = [item('a')]
            with self.assertRaises(ValueError):
                audit_splits(splits, path)
            path.write_text(json.dumps({'splits': {'train': ['a'], 'dev': ['a'], 'test': ['c']}}))
            with self.assertRaisesRegex(ValueError, 'overlap'):
                audit_splits(splits, path)

    def test_generation_counts(self):
        graphs, report = audit_generated([[nx.path_graph(2)], [nx.Graph()], [None], None], 5)
        self.assertEqual((len(graphs), report['empty'], report['none_or_missing_leaf'], report['missing_records']), (1, 1, 2, 1))

    def test_orbit_failure_is_recorded_and_inputs_unchanged(self):
        ref = nx.path_graph(2)
        ref.add_edge(0, 0)
        gen = nx.path_graph(2)
        calls = iter([np.ones((2, 15)), RuntimeError('failed')])
        def fake_orca(graph):
            result = next(calls)
            if isinstance(result, Exception):
                raise result
            return result
        with patch('utils.eval_helper.orca', side_effect=fake_orca):
            _, counts = score_graphs([ref], [gen])
        self.assertEqual(counts['generated_failed'], 1)
        self.assertTrue(ref.has_edge(0, 0))


if __name__ == '__main__':
    unittest.main()
