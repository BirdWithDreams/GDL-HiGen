"""Prospective evaluation: PSD Laplacian-TV kernel and explicit split routing.

This module never invokes a HiGen model/decoder. Old metric files/functions stay
unchanged. Random baselines are optional and always fitted on training sources.
"""
import argparse
import copy
from collections import defaultdict
import json
import lzma
import math
import os
from pathlib import Path
import pickle
import random

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import networkx as nx
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance
from scripts.protocol_training import (ROOT, atomic_json, canonical_hash, digest,
                                       path_from_root, resolve_protocol, trusted_load)
from utils.structural_metrics import binary_projection, histogram_mmd, validate_hierarchy

CONTRACT = dict(kernel='laplacian_tv',bandwidth=1.,clustering_bins=100,
                projection='positive_weight_binary',baseline_attempts_per_edge=20)


def load_graphs(path):
    path=Path(path)
    with (lzma.open(path,'rb') if path.suffix=='.xz' else path.open('rb')) as f:return pickle.load(f)


def histograms(graphs, kind, bins=100, width=None):
    if not graphs or any(not len(g) for g in graphs):raise ValueError('Nonempty graphs required; no filtering')
    if kind=='degree':
        width=width or 1+max(max(dict(g.degree()).values()) for g in graphs)
        hist=[np.bincount(list(dict(g.degree()).values()),minlength=width).astype(float) for g in graphs]
    elif kind=='clustering':
        hist=[np.histogram(list(nx.clustering(g,weight=None).values()),bins=bins,range=(0,1))[0].astype(float) for g in graphs]
    else:raise ValueError('Unknown histogram')
    return np.stack([v/v.sum() for v in hist])


def laplacian_tv_gram(vectors, bandwidth=1.):
    """exp(-||p-q||_1/(2*tau)), PSD for every tau>0 (Laplacian L1).

    Unlike the historical Gaussian of SQUARED TV, this uses TV to power one.
    """
    if not math.isfinite(bandwidth) or bandwidth<=0:raise ValueError('Positive finite bandwidth required')
    return np.exp(-cdist(vectors,vectors,'cityblock')/(2*bandwidth))


def psd_mmd2(reference, generated, kind, bins=100, bandwidth=1.):
    combined=reference+generated
    vectors=histograms(combined,kind,bins=bins);k=laplacian_tv_gram(vectors,bandwidth)
    n,m=len(reference),len(generated)
    if not n or not m:raise ValueError('Two nonempty sets required')
    return float(k[:n,:n].mean()+k[n:,n:].mean()-2*k[:n,n:].mean())


def diversity(graphs):
    import igraph as ig
    classes=defaultdict(int);labeled=set()
    for g in graphs:
        nodes=list(g);mapping={node:i for i,node in enumerate(nodes)}
        h=ig.Graph(n=len(g),edges=[(mapping[u],mapping[v]) for u,v in g.edges()])
        h=h.permute_vertices(h.canonical_permutation())
        signature=(len(g),tuple(sorted(tuple(sorted(e)) for e in h.get_edgelist())))
        classes[signature]+=1
        labeled.add((tuple(sorted(map(str,g))),tuple(sorted(tuple(sorted((str(u),str(v)))) for u,v in g.edges()))))
    count=len(graphs)
    return dict(samples=count,exact_topology_classes=len(classes),uniqueness_fraction=len(classes)/count,
                labeled_binary_unique=len(labeled),class_sizes=sorted(classes.values(),reverse=True),
                method='BLISS exact binary canonical labeling; high diversity is not necessarily fidelity')


def graph_scalars(g):
    n=len(g)
    if not n or g.is_directed() or g.is_multigraph() or nx.number_of_selfloops(g):raise ValueError('Invalid simple topology')
    return dict(nodes=n,edges=g.number_of_edges(),density=float(nx.density(g)),
                mean_degree=float(sum(dict(g.degree()).values())/n),
                mean_clustering=float(nx.average_clustering(g,weight=None)),
                triangles=int(sum(nx.triangles(g).values())//3),connected=nx.is_connected(g),
                components=nx.number_connected_components(g))


def evaluate_graphs(reference, samples, *, hierarchical=True, contract=None):
    contract=contract or CONTRACT
    if contract!=CONTRACT:raise ValueError('Unrecognized evaluation contract')
    if not reference or not samples:raise ValueError('Nonempty sets required')
    # NetworkX read views can populate cached attributes. Work on copies so even
    # the callers' in-memory weighted objects remain byte-for-byte unchanged.
    reference=copy.deepcopy(reference);samples=copy.deepcopy(samples)
    validity=[];projected=[];weights=[]
    for index,sample in enumerate(samples):
        hierarchy_error=None;basic_error=None
        if hierarchical:
            try:validate_hierarchy(sample)
            except Exception as exc:hierarchy_error=f'{type(exc).__name__}: {exc}'
        try:
            leaf=sample[-1] if hierarchical else sample
            original_weights=[float(d.get('edge_weight',d.get('weight',1))) for _,_,d in leaf.edges(data=True)]
            basic_valid=bool(len(leaf)) and not leaf.is_directed() and not leaf.is_multigraph() and not nx.number_of_selfloops(leaf) and all(math.isfinite(w) and w>0 and w.is_integer() for w in original_weights)
            g=binary_projection(leaf);graph_scalars(g);projected.append(g)
            weights.append(dict(binary_edges=g.number_of_edges(),weighted_mass=sum(original_weights),maximum_weight=max(original_weights,default=0)))
        except Exception as exc:basic_valid=False;basic_error=str(exc)
        validity.append(dict(sample=index,basic_valid=bool(basic_valid),basic_error=basic_error,
                             hierarchy_valid=hierarchy_error is None if hierarchical else None,hierarchy_error=hierarchy_error))
    result=dict(reference_count=len(reference),generated_count=len(samples),validity=validity,
                basic_valid_count=sum(v['basic_valid'] for v in validity),
                hierarchy_valid_count=sum(v['hierarchy_valid'] for v in validity) if hierarchical else None,
                kernel=dict(**contract,estimator='biased V-statistic, diagonals included; floating tolerance 1e-12; no clipping'),
                weight_diagnostics=weights)
    if len(projected)!=len(samples):
        result['metrics_unavailable']='Undefined topology in at least one retained sample; no valid-only subset substituted'
        return result
    real=[binary_projection(g) for g in reference]
    for kind in ['degree','clustering']:
        result['psd_mmd2_'+kind]=psd_mmd2(real,projected,kind,bins=contract['clustering_bins'],bandwidth=contract['bandwidth'])
        result['historical_gaussian_squared_tv_mmd2_'+kind]=histogram_mmd(real,projected,kind,bins=100,sigma=1.)
    a,b=[graph_scalars(g) for g in real],[graph_scalars(g) for g in projected]
    for key in ['nodes','density','mean_degree','mean_clustering','triangles']:
        av,bv=[r[key] for r in a],[r[key] for r in b]
        result[key]=dict(reference=av,generated=bv,wasserstein_1=float(wasserstein_distance(av,bv)),
                         reference_mean=float(np.mean(av)),generated_mean=float(np.mean(bv)),
                         absolute_mean_difference=abs(float(np.mean(av)-np.mean(bv))))
    result['scalar_units']=dict(nodes='nodes',density='edge fraction',mean_degree='neighbors per node',mean_clustering='coefficient',triangles='triangles per graph')
    result['node_error_definition']='Unpaired empirical W1; no arbitrary indexed MAE'
    result['connectivity_fraction']=float(np.mean([r['connected'] for r in b]));result['per_graph']=b
    result['diversity']=diversity(projected)
    return result


def random_baselines(training_graphs, training_ids, seed, count, attempts_per_edge=20):
    if not training_graphs or len(training_ids)!=len(training_graphs) or count<1:raise ValueError('Invalid training baseline inputs')
    training_graphs=copy.deepcopy(training_graphs)
    rng=random.Random(seed);er=[];switched=[];records=[]
    for sample in range(count):
        index=rng.randrange(len(training_graphs));source=binary_projection(training_graphs[index])
        graph_seed=seed*1000+sample
        er.append(nx.gnp_random_graph(len(source),nx.density(source),seed=graph_seed))
        g=source.copy();edges=list(g.edges());r=random.Random(graph_seed+1000000000);accepted=0
        attempts=attempts_per_edge*len(edges) if len(edges)>1 else 0
        for _ in range(attempts):
            i,j=r.sample(range(len(edges)),2);u,v=edges[i];x,y=edges[j]
            if r.randrange(2):u,v=v,u
            if r.randrange(2):x,y=y,x
            if len({u,v,x,y})<4 or g.has_edge(u,x) or g.has_edge(v,y):continue
            g.remove_edges_from([(u,v),(x,y)]);g.add_edges_from([(u,x),(v,y)])
            edges[i]=(u,x);edges[j]=(v,y);accepted+=1
        if dict(g.degree())!=dict(source.degree()):raise RuntimeError('Degree invariant failed')
        switched.append(g)
        records.append(dict(sample=sample,training_source_id=training_ids[index],nodes=len(source),density=nx.density(source),
                            graph_seed=graph_seed,switch_seed=graph_seed+1000000000,attempts=attempts,accepted=accepted))
    return dict(er_train_joint=er,degree_switch_train=switched),dict(seed=seed,fit_source_ids=training_ids,draws=records,
               method='Training empirical joint size/density ER; fixed-attempt degree switches, no uniform mixing claim or connectivity rejection')


def route_reference(cache, split, stage):
    if split not in ['validation','test'] or stage not in ['development','final']:raise ValueError('Explicit validation/test and stage required')
    if stage=='development' and split!='validation':raise ValueError('Development cannot access test references')
    key='dev' if split=='validation' else 'test'
    raw=load_graphs(Path(cache['folder'])/'raw_graphs.pickle');positions=cache['manifest']['splits'][key]
    train_positions=cache['manifest']['splits']['train']
    return ([raw[i] for i in positions],[cache['source_ids'][i] for i in positions],
            [raw[i] for i in train_positions],cache['split_source_ids']['train'])


def validate_sampling_metadata(meta, count, fitting):
    roots=meta.get('root_statistics');rng=meta.get('rng')
    if not isinstance(meta.get('seed'),int) or meta.get('resets_inside_loop')!=0 or not roots or not rng:raise ValueError('Require seed, root_statistics and continuous RNG metadata')
    if len(roots)!=count or len(rng)!=count:raise ValueError('Sampling metadata/sample count mismatch')
    # A deterministic decoder path may consume no RNG. Continuity, not unique
    # before-states, is the invariant; repeated states alone are not a reset.
    if any(rng[i]['torch_after']!=rng[i+1]['torch_before'] for i in range(len(rng)-1)):raise ValueError('Sampling RNG reset/discontinuity')
    allowed={tuple(row) for row in fitting['root_statistics']}
    if any(tuple(row) not in allowed for row in roots):raise ValueError('Root draw outside training-derived joint statistics')


def record_samples(run_dir, checkpoint, generated, sampling_metadata, output):
    """Provenance only, for an EXISTING artifact; no generation path."""
    run_dir=path_from_root(run_dir);checkpoint=path_from_root(checkpoint);generated=path_from_root(generated)
    identity=json.loads((run_dir/'identity.json').read_text());state=trusted_load(checkpoint)
    if state['identity_sha256']!=canonical_hash(identity):raise ValueError('Checkpoint/run identity mismatch')
    metadata_path=path_from_root(sampling_metadata);meta=json.loads(metadata_path.read_text())
    samples=load_graphs(generated);validate_sampling_metadata(meta,len(samples),identity['fitting'])
    report=dict(schema=1,generated_path=str(generated),generated_sha256=digest(generated),sample_count=len(samples),
                run_dir=str(run_dir),run_identity_sha256=canonical_hash(identity),checkpoint_path=str(checkpoint),
                checkpoint_sha256=digest(checkpoint),sampling_metadata_path=str(metadata_path),sampling_metadata_sha256=digest(metadata_path),
                sampling_seed=meta['seed'],fit_source_ids=identity['fitting']['source_ids'],
                rng_diagnostics=dict(distinct_before_states=len({r['torch_before'] for r in meta['rng']}),
                                     advanced_samples=sum(r['torch_before']!=r['torch_after'] for r in meta['rng'])),
                raw_source_sha256=identity['source_cache']['hashes']['raw_graphs.pickle'],
                decoding='Unchanged model decoder; this command records supplied generation provenance, not cryptographic proof of execution')
    if Path(output).exists():raise FileExistsError('Provenance exists; never overwrite')
    atomic_json(output,report);return report


def evaluate_artifact(context, generated, provenance_path, split, stage, output, baseline_seeds=()):
    # Guard reference routing before opening a graph artifact.
    if stage=='development' and split!='validation':raise ValueError('Development evaluation cannot use held-out test')
    generated=path_from_root(generated);provenance_path=path_from_root(provenance_path);output=Path(output)
    provenance=json.loads(provenance_path.read_text());cache=context['cache']
    if provenance['generated_sha256']!=digest(generated):raise ValueError('Generated artifact hash mismatch')
    if provenance['raw_source_sha256']!=cache['hashes']['raw_graphs.pickle'] or provenance['fit_source_ids']!=cache['split_source_ids']['train']:raise ValueError('Generated sample cohort/fitting mismatch')
    run_identity=json.loads((Path(provenance['run_dir'])/'identity.json').read_text())
    if canonical_hash(run_identity)!=provenance['run_identity_sha256']:raise ValueError('Run metadata changed')
    if run_identity['fitting']['source_ids']!=cache['split_source_ids']['train'] or run_identity['source_cache']['hashes']['raw_graphs.pickle']!=cache['hashes']['raw_graphs.pickle']:raise ValueError('Training run fitted a different cohort')
    for key in ['model','gt','posenc_SignNet','posenc_RWSE','posenc_Cycles']:
        if run_identity['resolved_model'][key]!=context['resolved'][key]:raise ValueError('Evaluation model settings differ from trained model')
    if run_identity['protocol']['evaluation']!=context['protocol']['evaluation']:raise ValueError('Evaluation contract differs from run')
    if digest(provenance['checkpoint_path'])!=provenance['checkpoint_sha256'] or digest(provenance['sampling_metadata_path'])!=provenance['sampling_metadata_sha256']:raise ValueError('Checkpoint/sampling metadata changed')
    samples=load_graphs(generated)
    if len(samples)!=provenance['sample_count']:raise ValueError('Artifact sample count changed')
    state=trusted_load(provenance['checkpoint_path'])
    if state['identity_sha256']!=canonical_hash(run_identity):raise ValueError('Checkpoint identity differs from run')
    sampling=json.loads(Path(provenance['sampling_metadata_path']).read_text())
    validate_sampling_metadata(sampling,len(samples),run_identity['fitting'])
    if sampling['seed']!=provenance['sampling_seed']:raise ValueError('Sampling seed mismatch')
    reference,ids,train,train_ids=route_reference(cache,split,stage)
    if output.exists():raise FileExistsError('Evaluation directory exists; no overwrite')
    output.mkdir(parents=True)
    result=dict(stage=stage,reference_split=split,reference_source_ids=ids,
                source_cache=cache,preprocessing=context['identity']['source_cache']['manifest']['identity'],
                evaluation_contract=CONTRACT,sample_provenance=provenance,
                sample_provenance_sha256=digest(provenance_path),
                environment=context['identity'].get('environment',{}),
                evaluation_code_sha256={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),ROOT/'utils/structural_metrics.py']},
                protocol_sha256=canonical_hash(context['protocol']),
                metrics=evaluate_graphs(reference,samples,contract=context['protocol']['evaluation']))
    atomic_json(output/'metrics.json',result)
    for seed in baseline_seeds:
        sets,metadata=random_baselines(train,train_ids,seed,len(samples))
        for method,graphs in sets.items():
            path=output/f'{method}-{seed}.pickle.xz'
            with lzma.open(path,'wb') as f:pickle.dump(graphs,f)
            atomic_json(output/f'{method}-{seed}.json',dict(provenance=metadata,reference_source_ids=ids,
                        stage=stage,reference_split=split,source_cache_id=cache['manifest'].get('cache_id'),
                        raw_source_sha256=cache['hashes']['raw_graphs.pickle'],evaluation_contract=CONTRACT,
                        artifact_sha256=digest(path),metrics=evaluate_graphs(reference,graphs,hierarchical=False)))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    record=sub.add_parser('record-samples')
    for key in ['run-dir','checkpoint','generated','sampling-metadata','output']:record.add_argument('--'+key,required=True)
    evaluate=sub.add_parser('evaluate')
    for key in ['config','generated','provenance','output']:evaluate.add_argument('--'+key,required=True)
    evaluate.add_argument('--split',choices=['validation','test'],required=True)
    evaluate.add_argument('--stage',choices=['development','final'],default='development')
    evaluate.add_argument('--baseline-seeds',nargs='*',type=int,default=[])
    args=p.parse_args()
    output=path_from_root(args.output)
    allowed=ROOT/'exp/protocol-engineering'
    if not output.is_relative_to(allowed) or output==allowed:p.error('New outputs must remain under exp/protocol-engineering')
    if args.command=='record-samples':record_samples(args.run_dir,args.checkpoint,args.generated,args.sampling_metadata,output)
    else:evaluate_artifact(resolve_protocol(args.config),args.generated,args.provenance,args.split,args.stage,output,args.baseline_seeds)


if __name__=='__main__':main()
