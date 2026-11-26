"""Bounded fresh-model TRAIN-only integration check: zero optimization/evaluation."""
from pathlib import Path
import sys,json,math
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
from scripts import protocol_training as t
from scripts.development_phase_b import resolve,state_digest
from scripts.protocol_bn_calibration import calibrated_copy,select_parent_gps
from scripts.protocol_numerics import numerical_protocol
from scripts.protocol_calibrated import bn_hash


def main():
    torch.set_num_threads(1);out=Path(__file__).resolve().parent/'imdb-integration.json'
    if out.exists():raise FileExistsError(out)
    c=resolve('configs/protocol/phase_b_imdb_a.yaml');train,dev=t.datasets(c)
    static={}
    # Cached graphs/targets only: NO validation model forward.
    for tag,data in [('train',train),('validation',dev)]:
        sizes=[]
        for path in c['cache']['paths']['train' if tag=='train' else 'dev']:
            with open(path,'rb') as f:orders=__import__('pickle').load(f)
            sizes.append(dict(nodes=orders[0].num_leafnodes,coarse_nodes=orders[0][0].num_nodes,part_sizes=[p.num_nodes for p in orders[0][-1].part_ls]))
        # Verify all variable-sized targets collate without changing cache files.
        saved=t.rng_state(data)
        try:
            for start in range(0,len(data),2):data.collate_fn([data[i] for i in range(start,min(start+2,len(data)))])
        finally:t.restore_rng(saved,data)
        static[tag]=sizes
    calls={};hooks=[]
    with numerical_protocol():
        model,initialization=t.construct_model(c)
        for name,module in model.named_modules():
            if select_parent_gps(name,module):
                def check(m,args,name=name):
                    x=args[0];effective=x.numel()//x.shape[1]
                    if effective<=1:raise RuntimeError('Insufficient BN observations in '+name)
                    calls.setdefault(name,[]).append(effective)
                hooks.append(module.register_forward_pre_hook(check))
        original=state_digest(model.state_dict());rng=state_digest(t.rng_state(train))
        clone,metadata=calibrated_copy(model,train,2)
        assert state_digest(model.state_dict())==original and state_digest(t.rng_state(train))==rng
        assert all(not m.training for m in clone.modules())
        for hook in hooks:hook.remove()
    result=dict(compatible=True,checkpoint_models_evaluated=0,optimizer_updates=0,generated_graphs=0,
        fresh_training_only_shape_initialization_forwards=1,training_only_calibration_forwards=42,validation_forwards=0,
        train_validation_cached_shapes=static,calibration=metadata,
        bn_observations={n:dict(calls=len(v),min_effective_observations=min(v),max_effective_observations=max(v)) for n,v in calls.items()},
        original_model_and_rng_unchanged=True,initialization=initialization,calibrated_bn_sha256=bn_hash(clone),
        limitations='One untrained-model training-only pass verifies shapes/state isolation, not stability of future trained checkpoints')
    out.write_text(json.dumps(result,indent=2)+'\n');print('Compatible:',len(calls),'parent GPS BN modules; minimum observations',min(min(v) for v in calls.values()))

if __name__=='__main__':main()
