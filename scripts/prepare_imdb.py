"""Bounded structure-only IMDB SC0 preprocessing and preservation audits."""
import argparse
import json
from pathlib import Path
import shutil
import time

from easydict import EasyDict
import networkx as nx
import yaml

from utils.dataset.imdb_binary import selected_graphs,load_imdb_binary
from utils.dataset.synthetic_cache import prepare_cache
from utils.structural_metrics import validate_hierarchy,binary_projection,community_properties


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',required=True)
    parser.add_argument('--limit',type=int);parser.add_argument('--report-dir');args=parser.parse_args()
    c=EasyDict(yaml.safe_load(Path(args.config).read_text()));prepare_cache(c)
    start=time.perf_counter();dataset=load_imdb_binary(c.dataset,2,limit=args.limit)
    originals,ids=selected_graphs(c.dataset.imdb);communities=[]
    for index,orders in enumerate(dataset):
        hg=orders[0];levels=hg.to_networkx(level='all',add_child_cluster=True)
        validate_hierarchy(levels);assert nx.vf2pp_is_isomorphic(originals[index],levels[-1])
        assert all(d['edge_weight']==1 for _,_,d in levels[-1].edges(data=True))
        groups={}
        for node,data in levels[-1].nodes(data=True): groups.setdefault(int(data['part_id_of_node']),set()).add(node)
        groups=list(groups.values())
        communities.append({'source_index':ids[index],'sc0_count':len(groups),'sc0_largest':max(map(len,groups)),
                            'sc0_modularity':nx.community.modularity(levels[-1],groups,weight=None),
                            'greedy':community_properties(binary_projection(levels[-1]))})
    root=Path(c.dataset.data_path);manifest=json.loads((root/'manifest.json').read_text())
    assert sorted(sum(manifest['splits'].values(),[]))==list(range(len(originals)))
    audit={'cache_id':c.dataset.cache_id,'cache_path':str(root),'graphs_verified':len(dataset),
           'source_count':len(originals),'source_ids':ids,'split_counts':{k:len(v) for k,v in manifest['splits'].items()},
           'all_preserved_and_consistent':True,'input_width_fit_train_only':c.dataset.max_num_nodes_all,
           'raw_communities':communities,'seconds':time.perf_counter()-start}
    if args.report_dir:
        dest=Path(args.report_dir);dest.mkdir(parents=True,exist_ok=True)
        (dest/'dataset-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
        shutil.copy(root/'manifest.json',dest/'manifest.json');shutil.copy(root/'last_preprocessing.json',dest/'preprocessing.json')
    print(json.dumps(audit,indent=2))
