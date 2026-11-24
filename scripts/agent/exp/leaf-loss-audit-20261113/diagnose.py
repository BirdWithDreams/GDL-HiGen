"""Read-only checkpoint forwards and saved-graph scoring. No optimizer or training."""
import os,sys,json,hashlib,random,lzma,pickle,types
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import yaml

BASE=Path('/home/zhuraa/projects/GDL-HiGen')
SOURCE=BASE/'exp/lookup-fixed-96000-20261112/source'
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(SOURCE))
for name,sha in json.loads((SOURCE/'deployment_manifest.json').read_text())['files'].items():
    assert hashlib.sha256((SOURCE/name).read_bytes()).hexdigest()==sha,name
import model_higen as mh
from run_lookup_pair import policy
from higen_runner import HiGeN_Runner
from utils.arg_helper import get_config
from utils.graph_helper import PMF_stat_HG
from utils.higen_data import HigenData
from utils.sbm_monitor import MMDReference,graph_features,graphs_from_files,write_json

torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.matmul.allow_tf32=True
torch.backends.cudnn.allow_tf32=True
def seed(n=1234):
    random.seed(n);np.random.seed(n);torch.manual_seed(n)
seed()
raw=yaml.safe_load((SOURCE/'results/corrected/training.yaml').read_text())
(OUT/'diagnostic.yaml').write_text(yaml.safe_dump(raw))
config=get_config(str(OUT/'diagnostic.yaml'),exp_dir=str(OUT/'runtime'),tag='read-only',gpu=0)
config.use_amp,config.verbose=False,0
runner=HiGeN_Runner(config)
for tag in ('train','dev','test'):
    ordered=sorted(zip(getattr(runner,'file_names_'+tag),getattr(runner,'graphs_'+tag)))
    setattr(runner,'file_names_'+tag,[v[0] for v in ordered]);setattr(runner,'graphs_'+tag,[v[1] for v in ordered])
runner.stat_HG_pmf=PMF_stat_HG(runner.graphs_train)
runner.stat_HG_pmf.compute_stat_of_degree(runner.graphs_train)
config.model.stat_HG_pmf=runner.stat_HG_pmf;config.model.max_num_nodes=[6,201]
model=mh.Graph_Gen_MultiLevels(config).to(config.device)
warm=HigenData(config,runner.file_names_train,128)
with torch.no_grad():
    model.eval();model(warm.to_device(warm.collate_fn([warm[0],warm[1]]),config.device))
leaf=model.graph_gen_levels[-1].link_pred_part
assert leaf.dist=='mix_Bernouli' and not leaf.to_model_selfedge
capture={};records=[]
leaf.model_theta.register_forward_hook(lambda m,a,o:capture.update(theta=o.detach()))
orig_mix=mh.get_mixture_nll
def mix(*a,**kw):
    result=orig_mix(*a,**kw)
    if capture.get('active'):
        capture.update(alpha=kw['log_alpha'].detach(),component=kw['nlls'].detach(),mixture=result.detach())
    return result
mh.get_mixture_nll=mix
orig_part=leaf.get_loss_gen_part
def part(*a,**kw):
    capture['active']=True
    try:return orig_part(*a,**kw)
    finally:capture['active']=False
leaf.get_loss_gen_part=part
orig_avg=leaf.get_nll_avg_level

def aggregate(values,g,eps=mh.EPS):
    weighted=values*g.num_nodes_of_part.double()*g.num_parts_inlevel.double()/g.num_leafedges.double()
    graph_values=[]
    for graph in torch.unique(g.bch_hg):
        parts=[]
        for p in torch.unique(g.part_id[g.bch_hg==graph]):
            mask=(g.bch_hg==graph)&(g.part_id==p)
            parts.append(weighted[mask].sum()/(eps+mask.sum()))
        v=torch.stack(parts)
        graph_values.append(v.sum()/(eps+(v!=0).sum()))
    v=torch.stack(graph_values)
    return v.sum()/(eps+(v!=0).sum())

def avg(nll,g,part_bipart,**kw):
    result=orig_avg(nll,g,part_bipart,**kw)
    theta=capture['theta'].double().clamp(-1e6,1e6)
    alpha=capture['alpha'].double().log_softmax(-1)
    counts=g.num_aug_edges.tolist()
    all_logits=[];all_y=[];all_p=[];prefix_by_t={t:[] for t in (1.,2.,4.,8.)}
    raw=[];cursor=0
    for i,n in enumerate(counts):
        logits=theta[:n,i,:];y=g.label[cursor:cursor+n].double();cursor+=n
        assert ((y==0)|(y==1)).all()
        for t in prefix_by_t:
            z=logits/t
            # Independent float64 Bernoulli log-likelihood, then exact mixture marginalization.
            component=(torch.logaddexp(torch.zeros_like(z),z)-y[:,None]*z).sum(0)
            prefix_by_t[t].append(-torch.logsumexp(alpha[i]-component,0))
        raw.append((torch.logaddexp(torch.zeros_like(logits),logits)-y[:,None]*logits).sum(0))
        if n:
            all_logits.append(logits.abs().flatten().cpu().numpy())
            all_y.append(y.cpu().numpy())
            all_p.append((logits.sigmoid()*alpha[i].exp()).sum(1).cpu().numpy())
    independently=torch.stack(prefix_by_t[1.])
    p=np.concatenate(all_p);y=np.concatenate(all_y);z=np.concatenate(all_logits)
    input_hash=hashlib.sha256()
    for v in (g.label,g.num_aug_edges,g.part_id,g.bch_hg,g.num_leafedges,g.num_nodes_of_part,g.parent_node_id):
        input_hash.update(v.cpu().numpy().tobytes())
    wrong=(p>=.5)!=(y==1)
    row={'leaf_nll':float(result),'independent_leaf_nll':float(aggregate(independently,g)),
        'raw_mixture_nll_per_candidate':float(independently.sum()/max(len(y),1)),
        'mixture_max_error':float((independently-capture['mixture'].double()).abs().max()),
        'component_max_error':float((torch.stack(raw)-capture['component'].double()).abs().max()),
        'normalized_max_error':abs(float(aggregate(independently,g))-float(result)),
        'normalizer_only_error':abs(float(aggregate(nll.double(),g))-float(result)),
        'best_expert_leaf_nll':float(aggregate(torch.stack(raw).min(1).values,g)),
        'gating_penalty_leaf':float(aggregate(independently-torch.stack(raw).min(1).values,g)),
        'mixture_entropy':float(-(alpha.exp()*alpha).sum(1).mean()),
        'no_epsilon_normalized':float(aggregate(independently,g,eps=0)),
        'temperature_leaf_nll':{str(t):float(aggregate(torch.stack(v),g)) for t,v in prefix_by_t.items()},
        'candidate_count':len(y),'prefix_count':len(counts),'input_hash':input_hash.hexdigest(),
        'edge_error':float(wrong.mean()),'brier':float(np.mean((p-y)**2)),
        'confident_wrong_99':float(np.mean(((p>.99)&(y==0))|((p<.01)&(y==1)))),
        'saturated_99':float(np.mean((p>.99)|(p<.01))),
        'abs_logit_mean':float(z.mean()),'abs_logit_p99':float(np.quantile(z,.99))}
    records.append(row)
    return result
leaf.get_nll_avg_level=avg

def load(step):
    path=SOURCE/'results/corrected'/f'step_{step:09d}.pth'
    with torch.serialization.safe_globals([torch.nn.parameter.UninitializedParameter,torch.nn.parameter.UninitializedBuffer]):
        payload=torch.load(path,map_location='cpu',weights_only=True)
    assert payload['training_state']['optimizer_step']==step
    model.load_state_dict(payload['model']);model.eval()
    return hashlib.sha256(path.read_bytes()).hexdigest()

diagnostics=[]
with policy(True),torch.no_grad():
    for step in (4800,35200,96000):
        for split,mode,sampling_seed in [('validation','eval',1234),('train','eval',1234)]+(
            [('validation','batchnorm_batch',1234),('validation','all_prefixes',1234),('validation','eval',2345),('validation','batch2',1234)] if step in (4800,96000) else []):
            sha=load(step);seed(sampling_seed);records.clear()
            files=runner.file_names_dev if split=='validation' else runner.file_names_train[:32]
            if mode=='batchnorm_batch':
                for module in model.modules():
                    if isinstance(module,torch.nn.modules.batchnorm._BatchNorm):module.train()
            config.dataset.num_subgraph_batch=100000 if mode=='all_prefixes' else 50
            ds=HigenData(config,files,len(files));ds.np_rand=np.random.RandomState(sampling_seed)
            size=2 if mode=='batch2' else 1
            for i in range(0,len(files),size):
                data=ds.to_device(ds.collate_fn([ds[j] for j in range(i,min(i+size,len(files)))]),config.device)
                loss,components=model(data,return_components=True)
                records[-1].update(files=[str(p) for p in files[i:i+size]],total=float(loss))
            means={k:float(np.mean([r[k] for r in records])) for k,v in records[0].items() if isinstance(v,(float,int))}
            means['temperature_leaf_nll']={str(t):float(np.mean([r['temperature_leaf_nll'][str(t)] for r in records])) for t in (1.,2.,4.,8.)}
            row={'step':step,'split':split,'mode':mode,'seed':sampling_seed,'sha256':sha,'means':means,'records':list(records)}
            diagnostics.append(row);write_json(OUT/'loss-diagnostics.json',diagnostics)
            print('DIAGNOSTIC',step,split,mode,sampling_seed,json.dumps(means),flush=True)

# Frozen pre-test checkpoint choices. Score already generated graphs, never resample models.
plan=json.loads((OUT/'selection-before-test.json').read_text())
test_paths=runner.file_names_test
assert {Path(p).name:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in test_paths}==plan['test_files']
reference=MMDReference(graphs_from_files(test_paths))
draws=np.random.default_rng(73651).permutation(96)[:80].reshape(2,40)
def score(pool,indices):
    features=graph_features([pool[i] for i in indices.ravel()])
    rows=[reference.compare({k:v[start:start+40] for k,v in features.items()})[0] for start in (0,40)]
    return {'draws':rows,'mean':{k:float(np.mean([r[k] for r in rows])) for k in rows[0]}}
scoring={'plan':plan,'generated_indices':draws.tolist(),'runs':{}}
train=graphs_from_files(runner.file_names_train)
scoring['real_baseline']=score(train,np.random.default_rng(73651).permutation(128)[:80].reshape(2,40))
for step in plan['steps']:
    folder=SOURCE if step!=4800 else BASE/'exp/lookup-pair-4800-20261112/source'
    path=folder/'results/corrected/evaluations'/f'step_{step:09d}'/'generated_graphs.pickle.xz'
    with lzma.open(path,'rb') as h:pool=[hg[-1] for hg in pickle.load(h)]
    assert len(pool)==96
    scoring['runs'][str(step)]=score(pool,draws)
    write_json(OUT/'paper-test-scores.json',scoring)
    print('PAPER_TEST',step,scoring['runs'][str(step)],flush=True)
runner.writer.close()
print('READ_ONLY_DIAGNOSTICS_COMPLETE',flush=True)
