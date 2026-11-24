import lzma
import pickle
from pathlib import Path
import networkx as nx
import numpy as np
from utils.evaluate_metrics import evaluate

root = Path('/workspace/higen-reproduction')
reference = pickle.load(open(root / 'data/DEV_TEST/enzyme/TEST_graphs_enzyme.pickle', 'rb'))

def describe(label, graphs):
    print(label, 'n=', len(graphs), flush=True)
    for field, f in [('nodes', lambda g: g.number_of_nodes()),
                     ('edges', lambda g: g.number_of_edges()),
                     ('components', nx.number_connected_components),
                     ('mean_degree', lambda g: 2*g.number_of_edges()/max(g.number_of_nodes(),1)),
                     ('clustering', nx.average_clustering),
                     ('loops', nx.number_of_selfloops)]:
        x = np.array([f(g) for g in graphs if g is not None and len(g)])
        print(field, 'min/median/mean/max', *np.round([x.min(),np.median(x),x.mean(),x.max()],3), flush=True)
    weights = [d.get('weight',1) for g in graphs if g is not None for _,_,d in g.edges(data=True)]
    print('edge weights:', 'n',len(weights),'greater than one',sum(w>1 for w in weights),'range',min(weights),max(weights),flush=True)

describe('test', reference)
for variant in ('higen','higen_m'):
    p = root / f'exp/reproduction/{variant}/enzyme/-/-/gen_graphs_epoch_0001000.pickle.xz'
    generated = [h[-1] for h in pickle.load(lzma.open(p,'rb')) if h[-1] is not None]
    describe(variant,generated)
    print('TV metrics', evaluate(reference,generated,['mmd_degree','mmd_clustering','mmd_4orbits']),flush=True)
