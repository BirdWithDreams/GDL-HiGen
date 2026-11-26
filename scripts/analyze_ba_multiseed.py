"""Audit BA runs and compare archived WS results without modifying historical files."""
import csv
import hashlib
from importlib.metadata import distributions
import json
import lzma
from pathlib import Path
import pickle
import platform
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from utils.graph_diversity import structural_diversity
from utils.hub_metrics import hub_summary
from utils.structural_metrics import compare_graph_sets


ROOT=Path('reports/ba-multiseed-2026-11-13')


def load_pickle(path):
    with (lzma.open(path,'rb') if str(path).endswith('.xz') else open(path,'rb')) as stream:
        return pickle.load(stream)


def checksum(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__=='__main__':
    protocol=json.loads((ROOT/'protocol.json').read_text())
    audit=json.loads((ROOT/'dataset-audit.json').read_text())
    manifest=json.loads((ROOT/'manifest.json').read_text())
    commands=json.loads((ROOT/'commands.json').read_text())
    rows=[];details={};initial=[]
    raw=load_pickle(Path(audit['cache_path'])/'raw_graphs.pickle')
    reference=[raw[i] for i in manifest['splits']['test']]
    (ROOT/'raw-diversity.json').write_text(json.dumps(structural_diversity(raw),indent=2)+'\n')
    for run in protocol['runs']:
        seed=run['training_seed'];name=f'seed{seed}';directory=Path(run['run_dir']);output=directory/'-generation60'
        e=json.loads((ROOT/f'{name}-evaluation.json').read_text())
        stats=load_pickle(directory/'train_stats.p')
        assert stats['optimizer_steps']==1260 and len(stats['epoch_mean_loss'])==30
        initial.append(stats['initial_materialized_parameter_sha256'])
        provenance=json.loads((directory/'data_provenance.json').read_text())
        assert provenance==json.loads((output/'data_provenance.json').read_text())
        assert provenance['cache_id']==audit['cache_id']
        for split,ids in manifest['splits'].items():
            assert provenance[split]==[f'ba120_n30_m2_{i:04d}' for i in ids]
        assert provenance['generation_statistics_fit_ids']==provenance['train']
        assert e['reference_ids']==manifest['splits']['test'] and e['reference_count']==24 and e['generated_count']==60
        a=json.loads((output/'sampling_rng_audit.json').read_text());b=a['batches']
        assert a['sampling_seed']==run['sampling_seed'] and len(b)==60
        assert len({x['torch_rng_before'] for x in b})==60
        assert all(x['torch_rng_before']!=x['torch_rng_after'] for x in b)
        assert all(b[i]['torch_rng_after']==b[i+1]['torch_rng_before'] for i in range(59))
        path=output/'gen_graphs_epoch_0000030.pickle.xz';before=checksum(path)
        weighted=load_pickle(path);leaves=[hg[-1] for hg in weighted]
        repeated=compare_graph_sets(reference,leaves)
        assert all(e[k]==v for k,v in repeated.items())
        diversity=structural_diversity(leaves)
        assert checksum(path)==before
        g=e['generated_summary'];h=e['hubs']['generated']['mean']
        row={'training_seed':seed,'sampling_seed':run['sampling_seed'],
             'degree_mmd2':e['mmd2_degree'],'clustering_mmd2':e['mmd2_clustering'],
             'nodes_mean':g['nodes_mean'],'nodes_sd_within_run':g['nodes_std'],'nodes_min':g['nodes_min'],'nodes_max':g['nodes_max'],
             'node_w1':e['node_count_wasserstein'],'mean_degree':g['mean_degree'],'mean_clustering':g['mean_clustering'],
             'connected_fraction':g['connectivity_fraction'],'valid_hierarchies':e['valid_count'],
             'binary_edges_mean':float(np.mean([p['edges'] for p in e['generated']])),
             'weighted_mass_mean':float(np.mean([sum(d['edge_weight'] for _,_,d in x.edges(data=True)) for x in leaves])),
             'maximum_edge_weight':max(d['edge_weight'] for x in leaves for _,_,d in x.edges(data=True)),
             'topology_classes':diversity['exact_binary_isomorphism_classes'],
             'unique_labeled_weighted':diversity['unique_labeled_weighted'],
             'max_degree_mean':h['max_degree'],'normalized_max_degree':h['normalized_max_degree'],
             'tail_fraction_ge8':h['fraction_degree_ge8'],'tail_fraction_ge12':h['fraction_degree_ge12'],
             'top10_degree_share':h['top10pct_degree_share'],'degree_gini':h['degree_gini'],
             'degree_centralization':h['degree_centralization'],'epoch1_loss':stats['epoch_mean_loss'][0],
             'epoch30_loss':stats['epoch_mean_loss'][-1],'optimizer_steps':stats['optimizer_steps'],
             'training_seconds':stats['training_seconds'],
             'train_process_seconds':next(c['seconds'] for c in commands if c['log']==name+'-train.log'),
             'generation_process_seconds':next(c['seconds'] for c in commands if c['log']==name+'-generate.log')}
        rows.append(row)
        details[name]={'row':row,'diversity':diversity,'epoch_losses':stats['epoch_mean_loss'],
                       'node_count_distribution':g['node_count_distribution'],
                       'rng_continuity_verified':True,'metric_recomputation_identical':True,
                       'initial_parameter_sha256':initial[-1],'weighted_sha256':before,
                       'checkpoint_sha256':checksum(directory/'model_snapshot_0000030.pth')}
        for src,suffix in [(directory/'config.yaml','checkpoint-config.yaml'),(directory/'data_provenance.json','data-provenance.json'),
                           (output/'sampling_rng_audit.json','rng-audit.json'),(output/'generation_size_trace.json','size-trace.json')]:
            shutil.copy(src,ROOT/f'{name}-{suffix}')
    assert len(set(initial))==3
    fields=('degree_mmd2','clustering_mmd2','nodes_mean','mean_degree','mean_clustering','max_degree_mean',
            'tail_fraction_ge8','tail_fraction_ge12','top10_degree_share','degree_gini','degree_centralization','node_w1')
    aggregate={k:{'mean':float(np.mean([r[k] for r in rows])),'sample_sd':float(np.std([r[k] for r in rows],ddof=1))} for k in fields}
    with (ROOT/'per-seed.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (ROOT/'aggregate.json').write_text(json.dumps(aggregate,indent=2)+'\n')
    (ROOT/'per-run-details.json').write_text(json.dumps(details,indent=2)+'\n')
    (ROOT/'environment.txt').write_text('\n'.join(sorted(f'{d.metadata["Name"]}=={d.version}' for d in distributions()))+'\n')
    (ROOT/'platform.txt').write_text(sys.version+'\n'+platform.platform()+'\n')
    # Read-only retrospective hub diagnostics on archived WS artifacts, no regeneration.
    ws=Path('reports/ws-multiseed-2026-11-13')
    ws_protocol=json.loads((ws/'protocol.json').read_text());ws_audit=json.loads((ws/'dataset-audit.json').read_text())
    comparisons={}
    for label in ('p000','p010','p100'):
        cache=Path(ws_audit[label]['cache_path']);source=load_pickle(cache/'raw_graphs.pickle')
        ids=json.loads((ws/f'{label}-manifest.json').read_text())['splits']['test']
        generated_hubs=[]
        for oldrun in [r for r in ws_protocol['runs'] if r['condition']==label]:
            file=Path(oldrun['run_dir'])/'-generation60/gen_graphs_epoch_0000030.pickle.xz'
            before=checksum(file);hg=load_pickle(file)
            generated_hubs.append(hub_summary([x[-1] for x in hg]));assert checksum(file)==before
        comparisons[label]={'reference':hub_summary([source[i] for i in ids]),'generated_runs':generated_hubs}
    (ROOT/'ws-retrospective-hubs.json').write_text(json.dumps(comparisons,indent=2)+'\n')
    protected=json.loads((ROOT/'historical-artifacts-sha256.json').read_text())
    assert all(checksum(path)==value for path,value in protected.items())
    (ROOT/'historical-preservation.json').write_text(json.dumps({'files_verified':len(protected),'all_unchanged':True},indent=2)+'\n')
    plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False})
    ws_agg=json.loads((ws/'aggregate.json').read_text())
    fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    for ax,key,title in zip(axes,('degree_mmd2','clustering_mmd2','nodes_mean'),('Degree MMD² ↓','Clustering MMD² ↓','Mean generated nodes')):
        for x,label in enumerate(('p000','p010','p100','BA')):
            a=aggregate[key] if label=='BA' else ws_agg[label][key]
            ax.errorbar(x,a['mean'],yerr=a['sample_sd'],fmt='o',capsize=5)
            values=[r[key] for r in rows] if label=='BA' else [d['row'][key] for n,d in json.loads((ws/'per-run-details.json').read_text()).items() if n.startswith(label)]
            ax.scatter(x+np.array([-.08,0,.08]),values,marker='x')
        ax.set(xticks=range(4),xticklabels=['WS 0','WS .1','WS 1','BA'],ylabel=title)
        if key=='nodes_mean': ax.axhline(30,color='black',linestyle='--')
    fig.suptitle('Graph-family comparison · same model/budget · dots ± sample SD; crosses: models')
    fig.savefig(ROOT/'comparison.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for run in protocol['runs']:
        name=f'seed{run["training_seed"]}';e=json.loads((ROOT/f'{name}-evaluation.json').read_text())
        axes[0].plot(np.arange(1,31)*42,details[name]['epoch_losses'],label=name)
        graphs=e['hubs']['generated']['per_graph'];width=max(len(g['degree_ccdf']) for g in graphs)
        ccdf=np.mean([np.pad(g['degree_ccdf'],(0,width-len(g['degree_ccdf']))) for g in graphs],axis=0)
        axes[1].plot(range(width),ccdf,label=name)
    refs=e['hubs']['reference']['per_graph'];width=max(len(g['degree_ccdf']) for g in refs)
    ccdf=np.mean([np.pad(g['degree_ccdf'],(0,width-len(g['degree_ccdf']))) for g in refs],axis=0)
    axes[1].plot(range(width),ccdf,'k--',label='BA test reference')
    axes[0].set(xlabel='Optimizer updates',ylabel='Epoch mean training NLL');axes[0].legend()
    axes[1].set(xlabel='Binary degree k',ylabel='Mean per-graph P(D ≥ k)',yscale='log',ylim=(.001,1.05));axes[1].legend(fontsize=8)
    fig.suptitle('BA training and degree-tail diagnostics (no power-law fit)')
    fig.savefig(ROOT/'training_hubs.png',dpi=180);plt.close(fig)
    print(json.dumps({'aggregate':aggregate,'per_seed':rows,'historical_files_unchanged':len(protected)},indent=2))
