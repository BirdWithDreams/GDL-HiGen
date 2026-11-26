"""Bounded provenance/cache checks only: no model construction or evaluation."""
import argparse
import csv
import json
import pickle
from pathlib import Path
from scripts import main_research_v1 as main
from scripts import protocol_training as t


def check_cache(cache):
    import networkx as nx
    from utils.structural_metrics import validate_hierarchy
    with open(Path(cache['folder'])/'raw_graphs.pickle','rb') as f:raw=pickle.load(f)
    checked=0
    for split,positions in cache['manifest']['splits'].items():
        if len(positions)!={'train':84,'dev':12,'test':24}[split]:raise ValueError('Wrong split counts')
        for index,path in zip(positions,cache['paths'][split]):
            with open(path,'rb') as f:orders=pickle.load(f)
            if len(orders)!=1:raise ValueError('Canonical ordering changed')
            hg=orders[0];props=cache['manifest']['graphs'][index];sid=cache['source_ids'][index];name=cache['manifest']['identity']['name']
            expected=f'{name}_source{sid:04d}' if 'source_ids' in cache['manifest'] else f'{name}_{index:04d}'
            if hg.hg_name!=expected or len(hg)!=2 or int(hg.num_leafnodes)!=props['nodes'] or int(hg.sum_leafedges)!=props['edges']:raise ValueError('Hierarchy source/shape mismatch')
            levels=hg.to_networkx(level='all',add_child_cluster=True,add_node_parts=False)
            validate_hierarchy(levels)
            if not nx.is_isomorphic(raw[index],levels[-1]):raise ValueError('Cached leaf differs from archived raw topology')
            if sum(int(part.num_nodes) for part in hg[-1].part_ls)!=props['nodes']:raise ValueError('Partition coverage mismatch')
            checked+=1
    return checked


def prepare(write=False):
    main.torch.set_num_threads(1)
    contexts=[];jobs={};caches={};unique={}
    for j in main.matrix()['jobs']:
        c=main.resolve(j,seal=False);contexts.append(c);unique.setdefault(j['condition'],c)
        jobs[j['job']]=dict(**j,config_sha256=t.digest(t.ROOT/j['config']),identity_sha256=t.canonical_hash(c['identity']),training=c['protocol']['training'],resolved=c['resolved'],fitting=c['identity']['fitting'],hierarchy_statistics=c['identity']['hierarchy_statistics'])
    t.assert_matched(contexts,same_cohort=False)
    for condition in unique:
        group=[c for c in contexts if c['protocol']['main']['condition']==condition];t.assert_matched(group)
    t.assert_matched([unique['imdb-a'],unique['imdb-b']],same_cohort=True)
    for c in unique.values():
        for cache in [c['cache'],c['validation_cache']]:
            if cache['folder'] not in caches:
                caches[cache['folder']]=dict(cache=cache,checked_hierarchies=check_cache(cache))
    # Bounded input integration: collate two train and two validation items,
    # verify ID routing; no model instantiation, forward, or loss evaluation.
    collated={}
    for condition,c in unique.items():
        training,dev=t.datasets(c)
        collated[condition]={}
        for name,ds in [('train',training),('validation',dev)]:
            batch=ds.collate_fn([ds[0],ds[1]])
            collated[condition][name]=dict(items=2,container=type(batch).__name__)
    result=dict(version='higen-main-v1',matrix_sha256=t.digest(main.MATRIX),jobs=jobs,caches=caches,collation=collated,
        no_models_constructed=True,no_training_generation_or_evaluation=True,
        protocol='width64; Adam .0001 constant; exact15000; checkpoints5000/10000/15000; validation250; no clipping',
        controls=dict(common_imdb_validation_cache=True,train_only_root_fitting=True,train_only_BN=True,heldout_prior_exposure=True,primary_checkpoint=15000),environment=contexts[0]['identity']['environment'])
    if write:
        if main.MANIFEST.exists():raise FileExistsError('Never overwrite readiness seal')
        t.atomic_json(main.MANIFEST,result)
        with (main.MANIFEST.parent/'matrix.csv').open('w',newline='') as f:
            fields=list(main.matrix()['jobs'][0]);w=csv.DictWriter(f,fields);w.writeheader();w.writerows(main.matrix()['jobs'])
    else:
        frozen=json.loads(main.MANIFEST.read_text())
        if frozen!=result:raise ValueError('Readiness seal changed')
    print(json.dumps(dict(jobs=len(jobs),caches=len(caches),checked_hierarchies=sum(v['checked_hierarchies'] for v in caches.values()),collation=collated,seal_verified=True,created_seal=write,no_models_constructed=True),indent=2))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seal',action='store_true');a=p.parse_args();prepare(a.seal)
