"""BA generation/cache contracts and analytic binary hub diagnostics."""
import copy
import json
from pathlib import Path
import unittest

from easydict import EasyDict
import networkx as nx
import yaml

from utils.dataset.barabasi_albert import generate_barabasi_albert
from utils.dataset.synthetic_cache import prepare_cache
from utils.dataset.watts_strogatz import split_indices
from utils.hub_metrics import hub_properties


class BAContracts(unittest.TestCase):
    def test_graphs(self):
        spec=dict(n=30,m=2,num_graphs=120,seed=241000)
        a,b=generate_barabasi_albert(spec),generate_barabasi_albert(spec)
        self.assertEqual(len(a),120)
        self.assertEqual(len({g.graph['seed'] for g in a}),120)
        for x,y in zip(a,b):
            self.assertEqual(set(x.edges()),set(y.edges()))
            self.assertTrue(nx.is_connected(x))
            self.assertEqual((len(x),x.number_of_edges()),(30,56))
            self.assertEqual(nx.number_of_selfloops(x),0)
        with self.assertRaises(ValueError):
            generate_barabasi_albert(dict(n=30,m=30,num_graphs=1,seed=1))

    def test_cache_splits_baseline(self):
        protocol=json.loads(Path('reports/ba-multiseed-2026-11-13/protocol.json').read_text())
        baseline=yaml.safe_load(Path('configs/ws_multiseed/higen_ws_p010_seed11101.yaml').read_text())
        identities=[]
        for run in protocol['runs']:
            c=EasyDict(yaml.safe_load(Path(run['config']).read_text()))
            self.assertEqual(c.model,baseline['model'])
            self.assertEqual(c.train,baseline['train'])
            splits=split_indices(120,c.dataset.train_ratio,c.dataset.dev_ratio,c.dataset.split_seed)
            self.assertEqual(list(map(len,splits.values())),[84,12,24])
            self.assertEqual(sorted(sum(splits.values(),[])),list(range(120)))
            prepare_cache(c); identities.append(c.dataset.cache_id)
            original=c.dataset.cache_id
            for key,value in [('seed',241001),('m',3)]:
                changed=copy.deepcopy(c); changed.dataset.ba[key]=value; prepare_cache(changed)
                self.assertNotEqual(original,changed.dataset.cache_id)
        self.assertEqual(len(set(identities)),1)

    def test_hubs(self):
        star=nx.star_graph(9)
        nx.set_edge_attributes(star,7.,'edge_weight')
        h=hub_properties(star)
        self.assertEqual(h['max_degree'],9)
        self.assertEqual(h['degree_centralization'],1.)
        self.assertEqual(h['fraction_degree_ge8'],.1)
        self.assertEqual(h['top10pct_degree_share'],.5)
        self.assertAlmostEqual(h['degree_mass_share_ge8'],.5)
        self.assertEqual(h['degree_ccdf'][8],.1)
        self.assertEqual(hub_properties(nx.cycle_graph(10))['degree_gini'],0.)


if __name__=='__main__': unittest.main()
