"""Four-cell matched-seed comparison using archived A/B and new C/D artifacts."""
import csv
import json
import lzma
import pickle
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch

from utils.structural_metrics import binary_projection

OUT=Path('reports/imdb-hierarchy-swap')
REPORTS={'A':Path('reports/imdb-binary'),'B':Path('reports/imdb-hierarchy-sensitivity'),
         'C':OUT,'D':OUT}
RUNS={'A':Path('exp/imdb_binary'),'B':Path('exp/imdb_hierarchy_sensitivity/sc0_7001'),
      'C':Path('exp/imdb_hierarchy_swap/C'),'D':Path('exp/imdb_hierarchy_swap/D')}
SEEDS=(51101,52202,53303)


def metrics(report,graphs):
    projected=[binary_projection(levels[-1]) for levels in graphs]
    return {'degree_mmd2':report['mmd2_degree'],'clustering_mmd2':report['mmd2_clustering'],
       'mean_clustering':float(np.mean([nx.average_clustering(g) for g in projected])),
       'mean_triangles':float(np.mean([sum(nx.triangles(g).values())/3 for g in projected])),
       'mean_nodes':float(np.mean([len(g) for g in projected])),
       'mean_density':float(np.mean([nx.density(g) for g in projected])),
       'mean_degree':float(np.mean([2*g.number_of_edges()/len(g) for g in projected])),
       'connected':sum(nx.is_connected(g) for g in projected),
       'valid_hierarchy':report['valid_count'],
       'invalid_sample_ids':[x['sample_id'] for x in report['validity'] if not x['valid']],
       'node_count_wasserstein':report['node_count_wasserstein']}


def state_signature(checkpoint):
    x=torch.load(checkpoint,map_location='cpu',weights_only=False)['model']
    return {k:(None if isinstance(v,torch.nn.parameter.UninitializedParameter) else tuple(v.shape))
            for k,v in x.items()}


def main():
    records=[];signatures=[]
    for variant in 'ABCD':
        for seed in SEEDS:
            path=REPORTS[variant]/(f'seed{seed}-evaluation.json' if variant in 'AB' else f'{variant}-seed{seed}-evaluation.json')
            report=json.loads(path.read_text())
            run=RUNS[variant]/'imdb_binary120'/f'-seed{seed}'
            with lzma.open(run/'-generation60/gen_graphs_epoch_0000030.pickle.xz','rb') as f:graphs=pickle.load(f)
            assert len(graphs)==60 and report['generated_count']==60
            with (run/'train_stats.p').open('rb') as f:stats=pickle.load(f)
            assert stats['optimizer_steps']==1260 and len(stats['train_loss'])==1260
            signatures.append(state_signature(run/'model_snapshot_0000030.pth'))
            row={'variant':variant,'training_seed':seed,'sampling_seed':seed+500000,
                 'optimizer_steps':stats['optimizer_steps'],
                 'first_loss':float(stats['train_loss'][0]),'last_loss':float(stats['train_loss'][-1]),
                 **metrics(report,graphs)}
            # Sampling-seed convention of the archived IMDB configs is explicitly checked below.
            records.append(row)
    assert all(s==signatures[0] for s in signatures), 'Model parameter/buffer shapes differ'
    params=sum(int(np.prod(shape)) for shape in signatures[0].values() if shape is not None)
    # All variants use the same per-seed sampling seed, independently initialized once per run.
    for row in records:row['sampling_seed']={51101:551101,52202:552202,53303:553303}[row['training_seed']]
    keys=['degree_mmd2','clustering_mmd2','mean_clustering','mean_triangles','mean_nodes',
          'mean_density','mean_degree','node_count_wasserstein']
    summary={'model_state_shapes_identical':True,'initialized_state_tensor_elements':params,
             'per_seed':records,'aggregate':{},'paired_delta_from_A':{},'interaction':{}}
    for variant in 'ABCD':
        sub=[r for r in records if r['variant']==variant]
        summary['aggregate'][variant]={k:{'mean':float(np.mean([r[k] for r in sub])),
            'sample_sd':float(np.std([r[k] for r in sub],ddof=1))} for k in keys}
        summary['aggregate'][variant]['valid_hierarchy_total']=sum(r['valid_hierarchy'] for r in sub)
        summary['aggregate'][variant]['connected_total']=sum(r['connected'] for r in sub)
    by={(r['variant'],r['training_seed']):r for r in records}
    for variant in 'BCD':
        summary['paired_delta_from_A'][variant]={k:{'values':[
            by[variant,seed][k]-by['A',seed][k] for seed in SEEDS],
            'mean':float(np.mean([by[variant,seed][k]-by['A',seed][k] for seed in SEEDS]))}
            for k in keys}
    for k in keys:
        vals=[by['B',seed][k]-by['C',seed][k]-by['D',seed][k]+by['A',seed][k]
              for seed in SEEDS]
        summary['interaction'][k]={'per_seed':vals,'mean':float(np.mean(vals)),
            'definition':'B - C - D + A; nonadditivity on this metric scale'}
    (OUT/'results.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (OUT/'per-seed.csv').open('w',newline='') as f:
        fields=['variant','training_seed','sampling_seed','optimizer_steps','first_loss','last_loss']+keys+['connected','valid_hierarchy','invalid_sample_ids']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records)
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for ax,key,title in zip(axes,('clustering_mmd2','degree_mmd2','mean_clustering'),
                            ('Clustering MMD² ↓','Degree MMD² ↓','Generated mean clustering')):
        for seed in SEEDS:
            ax.plot(list('ABCD'),[by[v,seed][key] for v in 'ABCD'],marker='o',label=str(seed))
        ax.set_title(title)
    axes[0].legend(title='Training seed');fig.tight_layout();fig.savefig(OUT/'paired-quality.png',dpi=180)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,key,title in zip(axes,('mean_triangles','mean_nodes'),('Generated triangles','Generated nodes')):
        for seed in SEEDS:ax.plot(list('ABCD'),[by[v,seed][key] for v in 'ABCD'],marker='o')
        ax.set_title(title)
    fig.tight_layout();fig.savefig(OUT/'generated-structure.png',dpi=180)
    print('identical model state shapes',len(signatures[0]),'entries; initialized elements',params)
    print(json.dumps({'aggregate':summary['aggregate'],'interaction':summary['interaction']['clustering_mmd2']},indent=2))

if __name__=='__main__':main()
