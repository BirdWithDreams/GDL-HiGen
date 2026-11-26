"""Saved graph diagnostics only; no model, decoder, or training imports."""
from collections import Counter
import json,lzma,math,pickle
from pathlib import Path


def community_records(levels,sample):
    """Retain failures explicitly; positive-weight binary projection is diagnostic."""
    rows=[]
    try:
        coarse,leaf=levels
        for community,attrs in coarse.nodes(data=True):
            nodes=set(map(int,attrs['child_nodes']))
            edges=[d for u,v,d in leaf.edges(data=True) if u in nodes and v in nodes]
            weights=[float(d.get('edge_weight',d.get('weight',1))) for d in edges]
            budget=float(coarse.get_edge_data(community,community,{}).get('edge_weight',0))
            rows.append(dict(sample=sample,community=int(community),nodes=len(nodes),
                binary_internal_edges=sum(w>0 for w in weights),weighted_internal_mass=sum(weights),
                parent_internal_budget=budget,maximum_weight=max(weights,default=0),
                weights_finite=all(math.isfinite(w) for w in weights),error=None))
    except Exception as error:rows.append(dict(sample=sample,error=str(error)))
    return rows


def distributions(rows):
    valid=[r for r in rows if r.get('error') is None]
    errors=[r for r in rows if r.get('error') is not None]
    return dict(community_count=len(valid),community_size_frequencies=None if errors else dict(sorted(Counter(str(r['nodes']) for r in valid).items())),
                communities_per_graph_frequencies=None if errors else dict(Counter(str(n) for n in Counter(r['sample'] for r in valid).values())),
                distribution_incomplete=bool(errors),errors=errors,
                weighting='Each community has equal weight in size frequencies; sample IDs preserved separately')


def record_existing(generated,output):
    output=Path(output)
    if output.exists():raise FileExistsError('Preserve community diagnostics')
    with lzma.open(generated,'rb') as f:graphs=pickle.load(f)
    rows=[r for i,g in enumerate(graphs) for r in community_records(g,i)]
    output.write_text(json.dumps(dict(samples=len(graphs),communities=rows,summary=distributions(rows)),indent=2)+'\n')
    return distributions(rows)


def record_cached_references(context,output):
    """Training/development community sizes only; no test hierarchy is opened."""
    output=Path(output)
    provenance={split:dict(manifest_sha256=cache['hashes']['manifest.json'],source_ids=cache['split_source_ids'][tag])
                for split,cache,tag in [('train',context['cache'],'train'),('validation',context['validation_cache'],'dev')]}
    if output.exists():
        old=json.loads(output.read_text())
        if old['provenance']!=provenance:raise ValueError('Community reference identity changed')
        return
    result={'provenance':provenance,'splits':{}}
    for split,cache,tag in [('train',context['cache'],'train'),('validation',context['validation_cache'],'dev')]:
        graphs=[];rows=[]
        for sid,path in zip(cache['split_source_ids'][tag],cache['paths'][tag]):
            with open(path,'rb') as f:hg=pickle.load(f)[0]
            sizes=[int(p.num_nodes) for p in hg[-1].part_ls]
            graphs.append(dict(source_id=sid,nodes=int(hg.num_leafnodes),communities=len(sizes),community_sizes=sizes))
            rows.extend(dict(sample=sid,nodes=n,error=None) for n in sizes)
        result['splits'][split]=dict(graphs=graphs,summary=distributions(rows))
    output.write_text(json.dumps(result,indent=2)+'\n')
