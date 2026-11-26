"""Read-only comparison at actual __getitem__ and collate boundaries."""
import json,pickle,random
from pathlib import Path
import numpy as np
import torch,yaml
from easydict import EasyDict
from utils.higen_data import HigenData
from utils.arg_helper import update_config_with_defaults
from utils.graph_helper import PMF_stat_HG

OUT=Path('reports/imdb-tensor-audit')
A=Path('data/imdb/cache/imdb_binary120/156e72e4b6362d89')
B=Path(json.load(open('reports/imdb-hierarchy-sensitivity/dataset-audit.json'))['cache_path'])

def tensors(x,p=''):
 if torch.is_tensor(x):return {p:x.detach().cpu()}
 if isinstance(x,(tuple,list)):
  out={}
  for i,v in enumerate(x):out.update(tensors(v,p+'/'+str(i)))
  return out
 if hasattr(x,'to_dict'):return tensors(x.to_dict(),p)
 if isinstance(x,dict):
  out={}
  for k,v in x.items():out.update(tensors(v,p+'/'+str(k)))
  return out
 if isinstance(x,(int,float,bool,np.number)):return {p:torch.as_tensor(x)}
 return {}

def diff(a,b):
 a=tensors(a);b=tensors(b);d=[]
 for k in sorted(set(a)|set(b)):
  if k not in a or k not in b:d.append(k+':missing');continue
  x,y=a[k],b[k]
  if x.shape!=y.shape or x.dtype!=y.dtype or not (torch.equal(x,y) or (x.is_floating_point() and torch.allclose(x,y,rtol=0,atol=0,equal_nan=True))):d.append(k)
 return d

def main():
 m=json.load(open(A/'manifest.json'));rows=json.load(open('reports/imdb-hierarchy-mechanism/paired-per-source.json'));keep={r['selection_index'] for r in rows if not r['coarse_nonisomorphic']}
 datasets=[]
 for root in (A,B):
  files=[root/'imdb_binary120/model_higen_train_BFSDC_precompute'/f'train_{i}.p' for i in range(84)]
  gs=[pickle.load(open(p,'rb')) for p in files]
  c=EasyDict(yaml.safe_load(Path('configs/imdb_binary/higen_imdb_seed51101.yaml').read_text()));update_config_with_defaults(c);c.dataset.max_num_nodes_all=55;c.model.max_num_nodes=PMF_stat_HG(gs).max_num_nodes;c.verbose=0
  datasets.append(HigenData(c,files,84))
 results=[]
 for rank,index in enumerate(m['splits']['train']):
  if index not in keep:continue
  trials=[]
  for seed in (51101,52202,53303):
   items=[];batches=[];post=[]
   for dataset in datasets:
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);dataset.np_rand=np.random.RandomState(seed)
    item=dataset[rank];items.append(item);batches.append(dataset.collate_fn([item]));post.append(dataset.np_rand.get_state())
   canonical={}
   for level in range(2):
    for role in range(3):
     aa,bb=batches[0][level][role],batches[1][level][role]
     if aa is None or bb is None:continue
     for edgekey,weightkey in [('edge_index','edge_weight'),('edge_index_aug','label')]:
      if edgekey not in aa or edgekey not in bb:continue
      def sig(g):
       edges=g[edgekey].t().tolist(); weights=g[weightkey].reshape(-1).tolist() if weightkey in g else [None]*len(edges)
       return sorted((tuple(e),weights[j] if len(weights)==len(edges) else None) for j,e in enumerate(edges))
      canonical[f'{level}/{role}/{edgekey}']=sig(aa)==sig(bb)
   trials.append({'canonical_edge_target_equal':canonical,'seed':seed,'item_differences':diff(items[0],items[1]),'batch_differences':diff(batches[0],batches[1]),
     'sampling_rng_post_equal':post[0][2:]==post[1][2:] and np.array_equal(post[0][1],post[1][1])})
  results.append({'source_id':m['source_ids'][index],'selection_index':index,'training_rank':rank,'trials':trials})
  print(m['source_ids'][index],[len(t['batch_differences']) for t in trials],flush=True)
 (OUT/'per-source.json').write_text(json.dumps(results,indent=2)+'\n')
 print('exact pairs',sum(all(not t['batch_differences'] for t in r['trials']) for r in results),'of',len(results))

if __name__=='__main__':main()
