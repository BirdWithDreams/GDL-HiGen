"""Manual-only train-fitted baseline generation and real/real calibration."""
import argparse
import json
import random
from pathlib import Path
from scripts import main_research_v1 as main
from scripts import protocol_metrics as m
from scripts import protocol_training as t


def disjoint_draw(ids,reference_count,seed):
    """Unpaired sample counts match the 12/60 or 24/60 reporting comparison."""
    if len(ids)<reference_count+60:raise ValueError('Insufficient disjoint training references')
    indices=list(range(len(ids)));random.Random(seed).shuffle(indices)
    return indices[:reference_count],indices[reference_count:reference_count+60]


def run(cohort,split,resume=False):
    j=next(j for j in main.matrix()['jobs'] if j['cohort']==cohort);c=main.resolve(j)
    stage='development' if split=='validation' else 'final'
    reference,reference_ids,train,train_ids=m.route_reference(c['cache'],split,stage)
    out=t.ROOT/'exp/main-research-v1/calibration'/cohort
    out.mkdir(parents=True,exist_ok=True)
    with t.run_lock(out):
        for seed in main.matrix()['baseline_seeds']:
            folder=out/f'baseline-{seed}';manifest=folder/'provenance.json'
            if manifest.exists():
                if not resume:raise FileExistsError(folder)
                provenance=json.loads(manifest.read_text())
                if provenance['raw_sha256']!=c['cache']['hashes']['raw_graphs.pickle'] or provenance['fit_source_ids']!=train_ids or provenance['contract']!=m.CONTRACT:raise ValueError('Baseline fitting provenance changed')
                if provenance['files']!={n:t.digest(folder/n) for n in provenance['files']}:raise ValueError('Baseline artifact changed')
            else:
                if folder.exists():raise RuntimeError('Partial baseline retained; inspect rather than silently redraw')
                folder.mkdir();sets,metadata=m.random_baselines(train,train_ids,seed,60,attempts_per_edge=20)
                for method,graphs in sets.items():main.save_pickle(folder/f'{method}.pickle.xz',graphs)
                provenance=dict(seed=seed,fit_source_ids=train_ids,raw_sha256=c['cache']['hashes']['raw_graphs.pickle'],metadata=metadata,contract=m.CONTRACT,files={f'{n}.pickle.xz':t.digest(folder/f'{n}.pickle.xz') for n in sets})
                t.atomic_json(manifest,provenance)
            for filename in provenance['files']:
                target=folder/f'{split}-{Path(filename).name}.json'
                if target.exists():
                    if not resume:raise FileExistsError(target)
                    old=json.loads(target.read_text())
                    if old['reference_source_ids']!=reference_ids or old['artifact_sha256']!=t.digest(folder/filename):raise ValueError('Baseline result provenance changed')
                    continue
                result=dict(stage=stage,reference_split=split,reference_source_ids=reference_ids,provenance=provenance,artifact_sha256=t.digest(folder/filename),metrics=m.evaluate_graphs(reference,m.load_graphs(folder/filename),hierarchical=False))
                t.atomic_json(target,result)
        for seed in main.matrix()['real_real_seeds']:
            path=out/f'real-real-{split}-{seed}.json'
            left,right=disjoint_draw(train_ids,len(reference),seed)
            record=dict(seed=seed,stage=stage,reference_split=split,raw_sha256=c['cache']['hashes']['raw_graphs.pickle'],contract=m.CONTRACT,left_ids=[train_ids[i] for i in left],right_ids=[train_ids[i] for i in right],fit_source_ids=train_ids,method='Disjoint training subsets matched to reference/generated counts; repeated subsets overlap across seeds')
            if path.exists():
                if not resume:raise FileExistsError(path)
                old=json.loads(path.read_text())
                if any(old[k]!=v for k,v in record.items()):raise ValueError('Real-real provenance changed')
                continue
            record['metrics']=m.evaluate_graphs([train[i] for i in left],[train[i] for i in right],hierarchical=False)
            t.atomic_json(path,record)


def cli():
    main.torch.set_num_threads(1)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--split',choices=['validation','test'],required=True);p.add_argument('--cohort',choices=['ws0','ws01','ws1','ba','imdb']);p.add_argument('--resume',action='store_true');a=p.parse_args()
    for cohort in ([a.cohort] if a.cohort else ['ws0','ws01','ws1','ba','imdb']):run(cohort,a.split,a.resume)


if __name__=='__main__':cli()
