"""Evaluate a fixed checkpoint on fully enumerated held-out teacher-forced targets.

Reports conditional loss sums, not likelihood of the final generated graph.
"""
import argparse
import json
import math
import pickle
import random
import tempfile
from pathlib import Path

import numpy as np
import torch

from check_heldout_loss import digest, summarize_item
from evaluation_audit import audit_splits
from heldout_raw_terms import capture_raw_terms, check_probability_terms
from higen_runner import HiGeN_Runner
from model_higen import Graph_Gen_MultiLevels
from utils.arg_helper import get_config
from utils.higen_data import HigenData
from utils.train_helper import load_model


def totals(raw):
    # Joint bipartites contain both directed copies, matching the original /2.
    # This convention is an explicit loss proxy, not a proven likelihood identity.
    return {f'{r["level"]}:{r["component"]}': math.fsum(r['raw_nll']) /
            (2 if r['component'] == 'bipart' else 1) for r in raw}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--cache', help='Dataset directory containing enzyme split caches; defaults to config cache')
    p.add_argument('--split', choices=['dev', 'test'], default='dev')
    p.add_argument('--limit', type=int, help='Optional positive graph limit for diagnostics')
    p.add_argument('--output', required=True, help='New JSON path')
    a = p.parse_args()
    output = Path(a.output)
    if output.exists() or (a.limit is not None and a.limit < 1):
        p.error('Output must be new; limit must be positive')
    random.seed(1234); np.random.seed(1234); torch.manual_seed(1234)
    torch.set_num_threads(4)
    with tempfile.TemporaryDirectory(prefix='higen-conditional-') as temp:
        cfg = get_config(a.config, exp_dir=temp, tag='evaluate', gpu=-1)
        if cfg.train.is_resume or cfg.dataset.is_overwrite_precompute or cfg.model.is_connected_graph:
            raise ValueError('Require false connectivity, no resume, no cache overwrite')
        if cfg.model.to_joint_aug_bp.lower() != 'all' or cfg.model.gen_completion != 'NumEdges_None':
            raise ValueError('Only joint bipartites and NumEdges_None are supported')
        cfg.train.batch_size = 2
        cfg.dataset.num_subgraph_batch = 100000
        runner = HiGeN_Runner(cfg)
        try:
            root = Path(a.cache) if a.cache else Path(cfg.dataset.data_path) / cfg.dataset.name
            files = {s: sorted((root / f'model_higen_{s}_BFSDC_precompute').glob('*.p')) for s in ['train','dev','test']}
            graphs = {}
            for s, paths in files.items():
                graphs[s] = []
                for path in paths:
                    with path.open('rb') as f: graphs[s].append(pickle.load(f))
            split = audit_splits(graphs, root / 'split_manifest.json')
            reference = audit_splits({'train':runner.graphs_train,'dev':runner.graphs_dev,'test':runner.graphs_test},
                                     Path(cfg.dataset.data_path) / cfg.dataset.name / 'split_manifest.json')
            if split != reference: raise ValueError('Ordering cache split differs from checkpoint cache')
            paths = files[a.split][:a.limit]
            dataset = HigenData(cfg, paths, len(paths), tag=a.split)
            model = Graph_Gen_MultiLevels(cfg).to('cpu')
            load_model(model, a.checkpoint, 'cpu'); model.eval()
            def score(indices):
                batch = dataset.collate_fn([dataset[i] for i in indices])
                with torch.no_grad(), check_probability_terms(), capture_raw_terms(model) as raw:
                    model(batch)
                return raw
            records=[]
            for i, path in enumerate(paths):
                hg=graphs[a.split][i][0]
                coverage=summarize_item(dataset[i],hg)
                for level in coverage:
                    if level and any(size != 1 for _,size in level['omitted_prefixes']):
                        raise ValueError('Noninitial prefix omitted')
                raw=score([i]); component=totals(raw)
                if component != totals(score([i])): raise ValueError('Repeated evaluation differs')
                value=math.fsum(component.values())
                records.append({'graph_id':str(hg[-1].id),'coverage':coverage,'components':component,
                                'conditional_loss_sum':value,'leaf_nodes':int(hg[-1].num_nodes),
                                'loss_per_leaf_node':value/int(hg[-1].num_nodes),'raw_terms':raw})
            batch_checks=[]
            for i in range(0,len(paths)-1,2):
                expected={k:sum(records[j]['components'].get(k,0) for j in (i,i+1)) for k in records[i]['components']}
                observed=totals(score([i,i+1]))
                error=max(abs(observed[k]-v) for k,v in expected.items())
                passed=all(math.isclose(observed[k],v,rel_tol=2e-5,abs_tol=2e-4) for k,v in expected.items())
                batch_checks.append({'indices':[i,i+1],'max_abs_difference':error,'passed':passed})
                # Canonical scores above always use one graph; batch discrepancies are audited.
            report={'estimand':'Fully enumerated teacher-forced conditional edge loss; sum of part NLLs plus half of pooled directed bipartite NLLs',
                    'evaluation_seed':1234,'normalization':'sum within graph; unweighted mean across graphs; per-node denominator is leaf node count',
                    'excludes':['empirical root probability','part-size and stopping probabilities','output isolate removal','best-of-several generation sampling'],
                    'claim':'Loss proxy; not full graph NLL or likelihood under the generation algorithm',
                    'split':split,'phase':a.split,'config_sha256':digest(a.config),'checkpoint_sha256':digest(a.checkpoint),
                    'cache':str(root.resolve()),'scoring_batch_size':1,'batch_checks':batch_checks,'graphs':records,
                    'mean_graph_loss':math.fsum(r['conditional_loss_sum'] for r in records)/len(records)}
            output.write_text(json.dumps(report,indent=2)+'\n')
        finally: runner.writer.close()
    print('Saved', output)

if __name__ == '__main__': main()
