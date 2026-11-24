import json,zipfile,pickle,hashlib,random
from pathlib import Path
import numpy as np
stage=Path.cwd().parent
out=stage/'data';out.mkdir(exist_ok=False)
report={}
for name in ('enzyme','DD2','Ego2'):
    groups={};counts={};old_hash={}
    with zipfile.ZipFile(stage/'input'/f'{name}.zip') as z:
        members=[n for n in z.namelist() if n.startswith(name+'/') and n.count('/')==1 and n.endswith('.p')]
        for n in sorted(members):
            hg=pickle.loads(z.read(n));leaf=hg[-1]
            edges=np.asarray(leaf.edge_index).T
            edges=sorted(set((min(int(a),int(b)),max(int(a),int(b))) for a,b in edges if a!=b))
            fingerprint=hashlib.sha256(json.dumps([int(leaf.num_nodes),edges]).encode()).hexdigest()
            assert len(hg)==2 and hg[0] is not None and int(leaf.num_nodes)>0
            for level in hg:
                assert int(level.edge_index.min())>=0 and int(level.edge_index.max())<int(level.num_nodes)
            groups.setdefault(fingerprint,[]).append((n,hg))
        for split in ('train','dev','test'):
            names=[n for n in z.namelist() if n.startswith(f'{name}/model_higen_{split}_') and n.endswith('.p')]
            counts[split]=len(names);old_hash[split]={hashlib.sha256(z.read(n)).hexdigest() for n in names}
    keys=sorted(groups);random.Random(1234).shuffle(keys)
    n=len(keys);pool=int(.8*n);val=int(.16*n)
    selections={'dev':keys[:val],'train':keys[val:pool],'test':keys[pool:]}
    records={};caps=[0,0]
    for split,keys_split in selections.items():
        folder=out/name/f'model_higen_{split}_BFSDC_precompute';folder.mkdir(parents=True)
        rows=[]
        for key in keys_split:
            for original,hg in groups[key]:
                path=folder/f'{split}_{len(rows):06d}.p'
                with path.open('wb') as f:pickle.dump([hg],f)
                caps=[max(c,int(g.num_nodes)) for c,g in zip(caps,hg)]
                rows.append({'file':str(path),'source':original,'graph_hash':key,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
        records[split]=rows
    assert not set(selections['train'])&set(selections['dev']) and not set(selections['train'])&set(selections['test'])
    report[name]={'original_base_count':len(members),'unique_labeled_graphs':n,'author_split_counts':counts,'author_train_dev_identical_pickles':len(old_hash['train']&old_hash['dev']),
        'split_counts':{k:len(v) for k,v in records.items()},'observed_max_nodes':caps,'records':records,'policy':'Seed1234, groups of identical labeled leaf graphs stay in one split;80% pool with16% total validation.'}
    print('DATA_AUDIT',name,report[name]['split_counts'],'caps',caps,flush=True)
(stage/'data_audit.json').write_text(json.dumps(report,indent=2))
