"""Structure-only TU selection, capacity, split, cache and historical metric contracts."""
import copy
import json
from pathlib import Path
import unittest
import lzma
import pickle

from easydict import EasyDict
import networkx as nx
import yaml

from utils.dataset.imdb_binary import source_graphs,selected_graphs
from utils.dataset.synthetic_cache import prepare_cache
from utils.dataset.watts_strogatz import split_indices
from utils.structural_metrics import compare_graph_sets,binary_projection


class IMDBContracts(unittest.TestCase):
    def test_source_and_selection(self):
        all_graphs=source_graphs('data/imdb/tu');self.assertEqual(len(all_graphs),1000)
        spec={'root':'data/imdb/tu','num_graphs':120,'selection_seed':341000}
        a,ids=selected_graphs(spec);b,ids2=selected_graphs(spec)
        self.assertEqual(ids,ids2);self.assertEqual(len(set(ids)),120)
        for g,h,source in zip(a,b,ids):
            self.assertEqual(set(g.edges()),set(h.edges()))
            self.assertEqual(g.graph['source_index'],source)
            self.assertTrue(all(not attrs for _,attrs in g.nodes(data=True)))
            self.assertNotIn('y',g.graph);self.assertNotIn('x',g.graph)

    def test_train_only_capacity_and_model(self):
        protocol=json.loads(Path('reports/imdb-binary/protocol.json').read_text());identities=[]
        baseline=yaml.safe_load(Path('configs/ba_multiseed/higen_ba_seed41101.yaml').read_text())
        for run in protocol['runs']:
            c=EasyDict(yaml.safe_load(Path(run['config']).read_text()))
            self.assertEqual(c.model,baseline['model']);self.assertEqual(c.train,baseline['train'])
            prepare_cache(c);identities.append(c.dataset.cache_id)
            graphs,ids=selected_graphs(c.dataset.imdb);splits=split_indices(120,.7,.1,2026)
            self.assertEqual(list(map(len,splits.values())),[84,12,24])
            self.assertEqual(c.dataset.max_num_nodes_all,max(len(graphs[i]) for i in splits['train']))
            self.assertEqual(c.dataset.max_num_nodes_all,55)
        self.assertEqual(len(set(identities)),1)

    def test_historical_metric_regression(self):
        root=Path('reports/ba-multiseed-2026-11-13')
        audit=json.loads((root/'dataset-audit.json').read_text());manifest=json.loads((root/'manifest.json').read_text())
        with open(Path(audit['cache_path'])/'raw_graphs.pickle','rb') as f: raw=pickle.load(f)
        with lzma.open('exp/ba_multiseed/ba120_n30_m2/-seed41101/-generation60/gen_graphs_epoch_0000030.pickle.xz','rb') as f: generated=pickle.load(f)
        old=json.loads((root/'seed41101-evaluation.json').read_text())
        new=compare_graph_sets([raw[i] for i in manifest['splits']['test']],[g[-1] for g in generated])
        for key,value in new.items(): self.assertEqual(old[key],value)
        self.assertAlmostEqual(nx.density(binary_projection(nx.cycle_graph(4))),2/3)


if __name__=='__main__': unittest.main()
