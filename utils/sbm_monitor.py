"""Comparable graph-level loss and cached TV-MMD monitoring for SBM runs."""

from contextlib import contextmanager
import json
import lzma
from pathlib import Path
import pickle
import random
import time

import networkx as nx
import numpy as np
from scipy.spatial.distance import cdist
import torch

from utils.eval_helper import orca, spectral_worker, simple_graph
from utils.higen_data import HigenData
from utils.graph_helper import HG

METRICS = {'mmd_degree': 1., 'mmd_clustering': .1, 'mmd_4orbits': 30., 'mmd_spectral': 1.}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


@contextmanager
def isolated_evaluation(model):
    states = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
              torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])
        if states[3] is not None:
            torch.cuda.set_rng_state_all(states[3])
        for module, mode in modes:
            module.training = mode


def graph_features(graphs):
    result = {key: [] for key in METRICS}
    for graph in graphs:
        graph = simple_graph(graph)
        degree = np.asarray(nx.degree_histogram(graph), dtype=float)
        clustering = np.histogram(list(nx.clustering(graph).values()), bins=100, range=(0,1))[0].astype(float)
        result['mmd_degree'].append(degree/degree.sum())
        result['mmd_clustering'].append(clustering/clustering.sum())
        result['mmd_4orbits'].append(orca(graph).mean(axis=0))
        result['mmd_spectral'].append(spectral_worker(graph))
    matrices = {}
    for name, rows in result.items():
        matrix = np.zeros((len(rows),max(len(row) for row in rows)))
        for index, row in enumerate(rows):
            matrix[index,:len(row)] = row
        matrices[name] = matrix
    return matrices


def kernel(a, b, sigma):
    width = max(a.shape[1],b.shape[1])
    a = np.pad(a,((0,0),(0,width-a.shape[1])))
    b = np.pad(b,((0,0),(0,width-b.shape[1])))
    return np.exp(-(cdist(a,b,metric='cityblock')/2)**2/(2*sigma**2))


class MMDReference:
    def __init__(self, graphs):
        self.features = graph_features(graphs)
        self.self_kernels = {name:kernel(values,values,METRICS[name]) for name,values in self.features.items()}

    def compare(self, generated, bootstrap=0, seed=1234):
        scores, intervals = {}, {}
        rng = np.random.default_rng(seed)
        if bootstrap:
            nr = len(next(iter(self.features.values())))
            ng = len(next(iter(generated.values())))
            # All sampling replicates share the same held-out reference graphs.
            # Resample those graphs together, while resampling generated graphs
            # independently for each sampling seed.
            wr = np.random.default_rng(1234).multinomial(nr,np.ones(nr)/nr,size=bootstrap)/nr
            wg = rng.multinomial(ng,np.ones(ng)/ng,size=bootstrap)/ng
        for name, sigma in METRICS.items():
            rr = self.self_kernels[name]
            gg = kernel(generated[name],generated[name],sigma)
            rg = kernel(self.features[name],generated[name],sigma)
            scores[name] = float(rr.mean()+gg.mean()-2*rg.mean())
            if bootstrap:
                values = np.einsum('bi,ij,bj->b',wr,rr,wr,optimize=True)
                values += np.einsum('bi,ij,bj->b',wg,gg,wg,optimize=True)
                values -= 2*np.einsum('bi,ij,bj->b',wr,rg,wg,optimize=True)
                intervals[name] = values
        return scores, intervals


def structure(hierarchy):
    coarse, leaf = hierarchy
    parts = {}
    for node, data in leaf.nodes(data=True):
        parts.setdefault(int(data['part_id_of_node']),[]).append(node)
    within = sum(leaf.subgraph(nodes).number_of_edges() for nodes in parts.values())
    capacity = sum(len(nodes)*(len(nodes)-1)/2 for nodes in parts.values())
    between_capacity = len(leaf)*(len(leaf)-1)/2-capacity
    budget = sum(float(coarse.get_edge_data(part,part,{}).get('edge_weight',0)) for part in parts)
    return {'nodes':len(leaf),'edges':leaf.number_of_edges(), 'mean_degree':2*leaf.number_of_edges()/len(leaf),
            'clustering':nx.average_clustering(leaf), 'communities':len(parts),
            'within_density':within/max(capacity,1),
            'between_density':(leaf.number_of_edges()-within)/max(between_capacity,1),
            'within_budget_error':within-budget}


def graphs_from_files(files):
    graphs = []
    for file in files:
        with open(file,'rb') as handle:
            graphs.append(pickle.load(handle)[0].to_networkx(level='all')[-1])
    return graphs


class SBMEvaluator:
    def __init__(self, config, runner, output, train_reference_files, audit_files, *,
                 sampling_seeds=(1234,2345,3456), generated_count=32, bootstrap=200):
        self.config, self.runner, self.output = config, runner, Path(output)
        self.sampling_seeds, self.generated_count, self.bootstrap = sampling_seeds, generated_count, bootstrap
        self.loss_files = {'train':runner.file_names_train,'validation':runner.file_names_dev,
                           'validation_audit':audit_files}
        self.references = {name:MMDReference(graphs_from_files(files)) for name,files in self.loss_files.items()}
        self.references['train_reference_128'] = MMDReference(graphs_from_files(train_reference_files))
        self.calibration = {}
        fixed = self.references['train_reference_128'].features
        for split in ('validation','validation_audit'):
            observations = []
            for seed in sampling_seeds:
                chosen = np.random.default_rng(seed).choice(len(next(iter(fixed.values()))),
                     min(generated_count,len(next(iter(fixed.values())))),replace=False)
                scores,_ = self.references[split].compare({key:value[chosen] for key,value in fixed.items()})
                observations.append(scores)
            for metric in METRICS:
                self.calibration[f'calibration/{split}/{metric}_x1000'] = 1000*float(np.mean([row[metric] for row in observations]))

    def losses(self, model, files, split):
        random.seed(1234)
        np.random.seed(1234)
        torch.manual_seed(1234)
        dataset = HigenData(self.config,files,len(files),tag=split)
        records = []
        for index, file in enumerate(files):
            data = dataset.to_device(dataset.collate_fn([dataset[index]]),self.config.device)
            loss, components = model(data,return_components=True)
            values = {'nll':float(loss), **{key:float(value) for key,value in components.items()}}
            if not all(np.isfinite(value) for value in values.values()):
                raise RuntimeError(f'Non-finite evaluation loss: {split} {file}')
            records.append({'file':str(file),**values})
        result = {key:float(np.mean([row[key] for row in records])) for key in records[0] if key!='file'}
        values = np.asarray([row['nll'] for row in records])
        for quantile in (50,90,95,100):
            result[f'graph_nll_p{quantile}'] = float(np.percentile(values,quantile))
        rng = np.random.default_rng(1234)
        means = values[rng.integers(0,len(values),size=(self.bootstrap or 1,len(values)))].mean(axis=1)
        result['graph_nll_ci95_low'], result['graph_nll_ci95_high'] = np.quantile(means,[.025,.975]).tolist()
        return result, records

    def evaluate(self, model, step, phase):
        start = time.monotonic()
        output = self.output/phase/'evaluations'/f'step_{step:09d}'
        output.mkdir(parents=True,exist_ok=False)
        scalars, graph_losses, replicates, hierarchies, structures = dict(self.calibration), {}, [], [], []
        with isolated_evaluation(model):
            for split, files in self.loss_files.items():
                values, graph_losses[split] = self.losses(model,files,split)
                scalars.update({f'{split}/'+('eval_' if split=='train' else '')+name:value
                                for name,value in values.items()})
            for seed in self.sampling_seeds:
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                roots = self.runner.stat_HG_pmf.sample2(self.generated_count)
                generated = []
                for index,(levels,nodes,weight,edges) in enumerate(roots):
                    root = HG.make_root_graph(num_leafnodes=nodes,sum_leafedges=weight,num_leafedges=edges,
                            n_levels=levels,hg_name=f'{phase}-{step}-{seed}-{index}').to(self.config.device)
                    hierarchy = model.generate([root])[0].to_networkx(level='all')
                    assert hierarchy[-1] is not None and len(hierarchy[-1])>0
                    generated.append(hierarchy[-1])
                    structures.append(structure(hierarchy))
                    hierarchies.append(hierarchy)
                features = graph_features(generated)
                row = {'seed':seed,'scores':{},'bootstrap':{}}
                for split, reference in self.references.items():
                    scores, intervals = reference.compare(features,
                        bootstrap=self.bootstrap if split=='validation' else 0,seed=seed)
                    row['scores'][split] = scores
                    row['bootstrap'][split] = {key:value.tolist() for key,value in intervals.items()}
                replicates.append(row)
        for split in self.references:
            for metric in METRICS:
                values = [row['scores'][split][metric] for row in replicates]
                mean, sd = float(np.mean(values)), float(np.std(values,ddof=1)) if len(values)>1 else 0.
                scalars[f'{split}/{metric}'] = mean
                scalars[f'{split}/{metric}_x1000'] = 1000*mean
                scalars[f'{split}/{metric}_std_x1000'] = 1000*sd
                if split=='validation' and self.bootstrap:
                    samples = np.mean([row['bootstrap'][split][metric] for row in replicates],axis=0)
                    lo, hi = np.quantile(samples,[.025,.975])
                    scalars[f'{split}/{metric}_bootstrap_low_x1000'] = float(1000*lo)
                    scalars[f'{split}/{metric}_bootstrap_high_x1000'] = float(1000*hi)
        for name in structures[0]:
            scalars[f'generation/{name}_mean'] = float(np.mean([row[name] for row in structures]))
        scalars['timing/evaluation_seconds'] = time.monotonic()-start
        result = {'optimizer_step':step,'phase':phase,'scalars':scalars,
                  'losses_by_graph':graph_losses,'replicates':replicates,'generated_statistics':structures,
                  'reference_counts':{key:len(next(iter(ref.features.values()))) for key,ref in self.references.items()},
                  'generated_per_seed':self.generated_count,'normalized_objective':'Unchanged repository objective, evaluated per source graph and averaged.'}
        with lzma.open(output/'generated_graphs.pickle.xz','wb') as handle:
            pickle.dump(hierarchies,handle)
        write_json(output/'metrics.json',result)
        return scalars, str(output/'metrics.json')
