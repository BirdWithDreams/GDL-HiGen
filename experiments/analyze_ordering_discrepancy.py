from pathlib import Path
import json,statistics as stats, collections, itertools, pickle, lzma, math
import networkx as nx
import numpy as np
from experiments.gran_comparison.inputs import load_graph, leaf_adjacency

root=Path('exp/gran_comparison_inputs_20261122')
data=json.load(open('results/gran_comparison_7layer_20261125/comparison.json'))
summary={}
for model,arms in data['models'].items():
 summary[model]={}
 for order,runs in arms.items():
  summary[model][order]={}
  for seed,item in runs.items():
   audit=json.load(open(Path(item['evaluation'])/'audit.json'))
   rows=[r for r in audit['runs'] if r['phase']=='validation' and r['epoch']==item['selected_epoch']]
   sizes=[n for r in rows for n in r['native']['node_counts']]
   isolates=[n for r in rows for n in r['native']['isolate_counts']]
   graphs=[]
   for gen in (1234,1235,1236):
    path=Path(item['evaluation'])/f"epoch_{item['selected_epoch']}_seed_{gen}"/'graphs.pickle.xz'
    with lzma.open(path,'rb') as f: graphs.extend(pickle.load(f))
   assert len(graphs)==336 and len(isolates)==336
   summary[model][order][seed]={
    'epoch':item['selected_epoch'],'test_mean':item['test_mean'],'generation_sd':item['generation_sd'],
    'native_mean_nodes':stats.mean(sizes),'native_mean_isolates':stats.mean(isolates),
    'native_graphs_with_isolates':sum(x>0 for x in isolates),
    'mean_edges':stats.mean(g.number_of_edges() for g in graphs),
    'mean_nodes':stats.mean(g.number_of_nodes() for g in graphs),
    'disconnected_graphs':sum(not nx.is_connected(g) for g in graphs)
   }
for model in summary:
 for order in summary[model]:
  r=summary[model][order]
  print(model,order,'mean nodes',round(stats.mean(x['mean_nodes'] for x in r.values()),2),'mean edges',round(stats.mean(x['mean_edges'] for x in r.values()),2),'isolated graphs',sum(x['native_graphs_with_isolates'] for x in r.values()),'/1008','disconnected',sum(x['disconnected_graphs'] for x in r.values()),'/1008')
print('BASE SEEDS')
for seed in ('1234','1235','1236'):
 print(seed,{m:summary[m]['bfsdc'][seed]['test_mean'] for m in summary})
print('RELATIVE EFFECTS')
for metric,v in data['metrics'].items():
 print(metric, v['mean_by_training_seed'],v['mean_by_ordering_seed'])
manifest=json.load(open(root/'bfsdc/enzyme/split_manifest.json'))
stats_by={}
for order in ('bfsdc','order_6578','order_6579','order_6580'):
 order_root=root/order/'enzyme'
 counters=collections.Counter()
 for path in sorted((order_root/'model_higen_train_BFSDC_precompute').glob('*.p')):
  graph=load_graph(path); leaf=graph[-1]
  adj=leaf_adjacency(graph)
  for i in range(1,len(adj)):
   counters['flat_total']+=1
   counters['flat_zero']+= int(not adj[i,:i].any())
  for part in leaf.part_ls:
   a=part.adj(True).numpy()
   for i in range(1,len(a)):
    counters['leaf_total']+=1
    counters['leaf_zero']+=int(not a[i,:i].any())
  counters['graphs']+=1
 stats_by[order]=dict(counters)
 print(order,dict(counters))
baseline = root/'bfsdc/enzyme/model_higen_train_BFSDC_precompute'
for order in ('order_6578','order_6579','order_6580'):
 maps=json.load(open(root/order/'permutations.json'))['old_to_new']
 vals=[]
 for path in baseline.glob('*.p'):
  graph=load_graph(path); arr=maps[str(graph[-1].id)]['leaf_old_to_new']
  vals.append(sum(arr[i]>arr[j] for i in range(len(arr)) for j in range(i+1,len(arr)))/(len(arr)*(len(arr)-1)/2))
 stats_by[order]['mean_normalized_kendall_graphs']=stats.mean(vals)
 print(order,'mean normalized inversion fraction',round(stats.mean(vals),4))
result={'source':'saved selected-checkpoint graphs, 3 generation seeds per trained model','generation_summary':summary,'ordering_statistics_training':stats_by}
output = Path('results/ordering_discrepancy_20261125.json')
with output.open('x') as f:
 json.dump(result, f, indent=2)
 f.write('\n')
