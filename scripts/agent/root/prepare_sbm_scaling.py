"""Prepare nested SBM training sets and an independent validation audit set."""

import argparse
import hashlib
import json
import pickle
import shutil
from pathlib import Path

import networkx as nx
import numpy as np

from utils.dataset.dataset_preprocessing import get_HG_of_orders


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('data/paper_candidates'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--extra-train', type=int, default=1152)
    parser.add_argument('--audit-validation', type=int, default=512)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source_hashes, identities, known, graph_caps = {}, {}, {}, [0, 0]

    def remember(hierarchy):
        leaf = hierarchy.to_networkx(level='all')[-1]
        key = nx.weisfeiler_lehman_graph_hash(leaf, iterations=3)
        for other in known.get(key, []):
            if nx.is_isomorphic(leaf, other):
                raise ValueError('Duplicate or isomorphic graph across prepared collections')
        known.setdefault(key, []).append(leaf)
        return leaf

    def folder(root, split):
        path = root/'SBM'/f'model_higen_{split}_BFSDC_precompute'
        path.mkdir(parents=True, exist_ok=True)
        return path

    roots = {name: args.output/name for name in ('small','large')}
    for split, expected in (('train',128), ('dev',32), ('test',40)):
        files = sorted((args.source/'SBM'/f'model_higen_{split}_BFSDC_precompute').glob('*.p'),
                       key=lambda p:int(p.stem.rsplit('_',1)[1]))
        assert len(files) == expected
        identities[split] = []
        for path in files:
            with path.open('rb') as handle:
                hierarchy = pickle.load(handle)[0]
            remember(hierarchy)
            identities[split].append(hierarchy.leaf_graph().id)
            source_hashes[str(path)] = digest(path)
            for root in roots.values():
                destination = folder(root,split)/path.name
                shutil.copy2(path,destination)
                assert digest(destination) == source_hashes[str(path)]
            if split == 'train':
                for level in range(2):
                    graph_caps[level] = max(graph_caps[level], hierarchy[level].num_nodes+1)
    assert len(set(sum(identities.values(),[]))) == 200
    original_raw = args.source/'sbm_200.pt'
    if original_raw.exists():
        source_hashes[str(original_raw)] = digest(original_raw)
    raw_folder = args.output/'new_raw_graphs'
    raw_folder.mkdir()
    metadata = []
    for split, count, seed_start in (('extra_train',args.extra_train,20261108),
                                      ('audit_validation',args.audit_validation,120261108)):
        target = folder(roots['large'],'train') if split == 'extra_train' else args.output/'audit_validation'
        target.mkdir(exist_ok=True)
        for index in range(count):
            seed = seed_start+index
            rng = np.random.RandomState(seed)
            communities = int(rng.randint(2,6))
            sizes = rng.randint(20,41,size=communities).tolist()
            probabilities = np.full((communities,communities),0.005)
            np.fill_diagonal(probabilities,0.3)
            graph = nx.stochastic_block_model(sizes,probabilities,seed=seed)
            nx.set_edge_attributes(graph,1,'weight')
            identity = f'suite_{split}_{index:04d}'
            hierarchy = get_HG_of_orders(graph,node_orders=['BFSDC'],num_levels=2,
                graph_name='SBM',g_id=identity,coarsening_alg='Louvain',louvain_seed=1234,
                level_startFromRoot=False,splice_out_inds={2:[],3:[1],4:[1,2],5:[1,2,3]})[0]
            assert all(hierarchy[level] is not None for level in range(2))
            assert hierarchy.leaf_graph().id == identity
            leaf = remember(hierarchy)
            filename = f'train_{128+index}.p' if split=='extra_train' else f'audit_{index}.p'
            with (target/filename).open('wb') as handle:
                pickle.dump([hierarchy],handle)
            with (raw_folder/f'{identity}.p').open('wb') as handle:
                pickle.dump(graph,handle)
            if split=='extra_train':
                for level in range(2):
                    graph_caps[level] = max(graph_caps[level],hierarchy[level].num_nodes+1)
            metadata.append({'id':identity,'split':split,'seed':seed,'community_sizes':sizes,
                'raw_nodes':len(graph),'retained_nodes':len(leaf),'raw_edges':graph.number_of_edges(),
                'retained_edges':leaf.number_of_edges(),'cache':str(target/filename),
                'sha256':digest(target/filename)})
            if (index+1)%50==0:
                print(json.dumps({'split':split,'prepared':index+1,'total':count}),flush=True)
    manifest = {'kind':'exploratory data-scaling suite','source_hashes':source_hashes,
        'original_ids':identities,'small_train':128,'large_train':128+args.extra_train,
        'validation':32,'test':40,'audit_validation':args.audit_validation,
        'generator':{'communities':[2,5],'community_nodes':[20,40],
                     'within_probability':0.3,'between_probability':0.005},
        'preprocessing':{'algorithm':'Louvain','seed':1234,'ordering':'BFSDC',
                         'levels':2,'disconnected':'retain largest component'},
        'common_node_embedding_input_dim':201,
        'common_generation_caps':[graph_caps[0],201],
        'new_graphs':metadata,'versions':{'networkx':nx.__version__,'numpy':np.__version__}}
    save_json(args.output/'manifest.json',manifest)
    print('SCALING_DATA_READY',flush=True)


if __name__ == '__main__':
    main()
