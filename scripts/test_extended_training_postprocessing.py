"""Exercise aggregation/plots with labeled archived-epoch30 fixtures, not new runs."""
import copy
import json
import lzma
from pathlib import Path
import pickle
import numpy as np
import networkx as nx
from scripts import extended_training as ex
from utils.structural_metrics import binary_projection


def main():
    destination=ex.OUT/'postprocessing-fixture'
    if destination.exists():raise RuntimeError('Preserving existing fixture; do not overwrite')
    seeds={'ws0':1101,'imdb-a':51101,'imdb-b':51101}
    historical_reports={'ws0':'reports/ws-multiseed-2026-11-13/p000-seed1101-evaluation.json',
        'imdb-a':'reports/imdb-binary/seed51101-evaluation.json',
        'imdb-b':'reports/imdb-hierarchy-sensitivity/seed51101-evaluation.json'}
    for condition,seed in seeds.items():
        original=json.loads((ex.ROOT/historical_reports[condition]).read_text())
        run=ex.ROOT/ex.CONDITIONS[condition]['historical'].format(seed)
        with lzma.open(run/'-generation60/gen_graphs_epoch_0000030.pickle.xz','rb') as f:graphs=pickle.load(f)
        leaf=[binary_projection(g[-1]) for g in graphs]
        fixture={**original,'condition':condition,'training_seed':seed,'epoch':30,
            'density':float(np.mean([nx.density(g) for g in leaf])),
            'triangles':float(np.mean([sum(nx.triangles(g).values())/3 for g in leaf])),
            'transitivity':float(np.mean([nx.transitivity(g) for g in leaf])),
            'fixture_note':'Archived original epoch30 data for CLI test; NOT extended training output'}
        folder=destination/condition/f'seed{seed}'
        ex.atomic_json(folder/'evaluation/epoch_0030/metrics.json',fixture)
        with (run/'train_stats.p').open('rb') as f:stats=pickle.load(f)
        ex.atomic_json(folder/'history.json',[{'epoch':i+1,'train_loss':float(loss),'validation_loss':None}
             for i,loss in enumerate(stats['epoch_mean_loss'])])
    ex.OUT=destination
    ex.plot()
    result=json.loads((destination/'aggregate.json').read_text())
    assert len(result['per_seed'])==3
    assert all(r['completed_seeds']==1 and r['mmd2_clustering']['sample_sd'] is None for r in result['summary'])
    pair=result['paired_imdb'][0]
    assert abs(pair['B_minus_A_clustering_mmd2']-(.44350468636462703-.18146167012862136))<1e-14
    assert all(abs(r['new_minus_archived_clustering_mmd2'])<1e-14 for r in result['epoch30_vs_historical'])
    assert len(list((destination/'plots').glob('*.png')))==7
    ex.atomic_json(destination/'test-result.json',{'passed':True,'fixture_only':True,
        'conditions':3,'uses_archived_epoch30_data_only':True,'plots':7,
        'new_models_trained':0,'new_graphs_generated':0,'single_seed_sd_is_null':True})
    print('Postprocessing tests pass; outputs are labeled archived-data fixtures only.')

if __name__=='__main__':main()
