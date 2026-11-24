"""Read-only analysis of existing graph samples; no training or generation."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
import sys, json, io, lzma, pickle, tarfile, csv
from pathlib import Path
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from utils.sbm_monitor import METRICS, graph_features, graphs_from_files, kernel, structure
OUT=Path(__file__).resolve().parent
OLD=ROOT/'exp/piz-sbm-production/paper-protocol'
DATA=ROOT/'data/paper_candidates/SBM'
PAPER=np.array([1.9,49.8,35.2,4.6])

def offdiag_mean(k):
    n=len(k)
    return float((k.sum()-np.trace(k))/(n*(n-1)))

def draw_scores(kk,kt,tt,draws):
    return np.array([kk[np.ix_(idx,idx)].mean()+tt.mean()-2*kt[idx].mean() for idx in draws])*1000

def main():
    inventory=json.loads((OLD/'checkpoint-inventory.json').read_text())
    plans=json.loads((OLD/'selection-before-test.json').read_text())
    test=graphs_from_files(sorted((DATA/'model_higen_test_BFSDC_precompute').glob('*.p')))
    train=graphs_from_files(sorted((DATA/'model_higen_train_BFSDC_precompute').glob('*.p')))
    tf=graph_features(test); rf=graph_features(train)
    result={'source_snapshot_utc':inventory['utc'],'scope':'existing saved samples only; conditional resampling, not training replication','runs':{},'kernel':{},'resampling':{},'real_structure':{}}
    for label,graphs in [('train',train),('test',test)]:
        result['real_structure'][label]={'count':len(graphs),'nodes':float(np.mean([len(g) for g in graphs])),
            'mean_degree':float(np.mean([2*g.number_of_edges()/len(g) for g in graphs])),
            'clustering':float(np.mean([nx.average_clustering(g) for g in graphs])),
            'connected_fraction':float(np.mean([nx.is_connected(g) for g in graphs]))}
    rng=np.random.default_rng(20261111)
    real_draws=np.array([rng.choice(len(train),40,replace=False) for _ in range(1000)])
    feature_sets={'train':rf,'test':tf}
    with tarfile.open(OLD/'selected-generated-graphs.tar') as archive:
        for name,picks in plans['picks'].items():
            pick=picks['latest']
            member=archive.extractfile(pick['generated'])
            hierarchies=pickle.loads(lzma.decompress(member.read()))
            graphs=[h[-1] for h in hierarchies]
            features=graph_features(graphs); feature_sets[name]=features
            rows=[structure(h) for h in hierarchies]
            hist=inventory['runs'][name]['rows']
            usable=[r for r in hist if r['step']>0]
            minloss=min(usable,key=lambda r:r['validation_nll'])
            result['runs'][name]={'latest_step':pick['step'],'evaluations':len(hist),
                'best_nll_step':minloss['step'],'best_nll':minloss['validation_nll'],
                'latest_nll':hist[-1]['validation_nll'],
                'nll_mmd_spearman':{key:float(spearmanr([r['validation_nll'] for r in usable],[r['validation_mmd'][i] for r in usable]).statistic) for i,key in enumerate(METRICS)},
                'structure':{key:float(np.mean([r[key] for r in rows])) for key in rows[0]},
                'connected_fraction':float(np.mean([nx.is_connected(g) for g in graphs])),
                'nonzero_budget_error_fraction':float(np.mean([r['within_budget_error']!=0 for r in rows]))}
            print(name,json.dumps(result['runs'][name]),flush=True)
    for i,(metric,sigma) in enumerate(METRICS.items()):
        tt=kernel(tf[metric],tf[metric],sigma)
        rr=kernel(rf[metric],rf[metric],sigma)
        rt=kernel(rf[metric],tf[metric],sigma)
        real_scores=draw_scores(rr,rt,tt,real_draws)
        diag={'test_offdiag_mean':offdiag_mean(tt),'train_offdiag_mean':offdiag_mean(rr),
              'real_cross_mean':float(rt.mean()),'test_fraction_offdiag_below_1e-6':float(np.mean(tt[~np.eye(len(tt),dtype=bool)]<1e-6)),
              'test_min_eigenvalue':float(np.linalg.eigvalsh(tt)[0]),'train_min_eigenvalue':float(np.linalg.eigvalsh(rr)[0])}
        res={'real_vs_test_40':{'median':float(np.median(real_scores)),'q025':float(np.quantile(real_scores,.025)),
              'q975':float(np.quantile(real_scores,.975)),'fraction_at_or_below_paper':float(np.mean(real_scores<=PAPER[i]))}}
        for name in plans['picks']:
            ff=feature_sets[name][metric]
            gg=kernel(ff,ff,sigma); gt=kernel(ff,tf[metric],sigma)
            draws=np.array([rng.choice(len(ff),40,replace=False) for _ in range(1000)])
            scores=draw_scores(gg,gt,tt,draws)
            res[name]={'median':float(np.median(scores)),'q025':float(np.quantile(scores,.025)),
                'q975':float(np.quantile(scores,.975)), 'fraction_at_or_below_paper':float(np.mean(scores<=PAPER[i]))}
            if name=='R1':
                diag.update(r1_offdiag_mean=offdiag_mean(gg),r1_cross_mean=float(gt.mean()))
                joint=np.block([[tt,gt.T],[gt,gg]])
                diag['test_plus_r1_min_eigenvalue']=float(np.linalg.eigvalsh(joint)[0])
        result['kernel'][metric]=diag;result['resampling'][metric]=res
        print(metric,json.dumps({'kernel':diag,'resampling':res}),flush=True)
    (OUT/'saved_graph_diagnostics.json').write_text(json.dumps(result,indent=2)+'\n')
    colors={'R1':'#0f766e','R2':'#d97706','R5':'#2563eb','R9':'#7c3aed','R10':'#dc2626'}
    fig,axes=plt.subplots(2,3,figsize=(15,8),layout='constrained')
    titles=['Validation normalized objective','Degree discrepancy','Clustering discrepancy','Orbit discrepancy','Spectral discrepancy']
    for j,ax in enumerate(axes.flat[:5]):
        for name,data in inventory['runs'].items():
            rows=[r for r in data['rows'] if r['step']>0]
            ax.plot([r['step']/1000 for r in rows],[r['validation_nll'] if j==0 else 1000*r['validation_mmd'][j-1] for r in rows],label=name,color=colors[name],lw=1.7,marker='.',ms=3)
        ax.set_title(titles[j],loc='left',fontweight='bold');ax.set_xlabel('Optimizer updates (thousands)');ax.grid(alpha=.2)
        if j>0:ax.set_ylabel('Logged 32-vs-32 statistic x 1,000')
    axes.flat[0].legend(ncol=3,fontsize=9)
    ax=axes.flat[5]
    scored=json.loads((OLD/'test-scores-40x40.json').read_text())
    xx=np.arange(4)
    ax.axhline(1,color='#777',ls='--',lw=1)
    for name in plans['picks']:
        vals=[1000*scored['runs'][name]['latest']['mean'][k] for k in METRICS]
        ax.plot(xx,np.array(vals)/PAPER,marker='o',label=name,color=colors[name])
    ax.set_xticks(xx,['Degree','Clust.','Orbit','Spec.']);ax.set_ylabel('Ratio to paper score');ax.set_title('40-vs-40 test / paper (descriptive)',loc='left',fontweight='bold');ax.grid(alpha=.2)
    fig.suptitle('HiGen SBM: loss and generated-graph metrics tell different stories\nOne training seed; R9 and R10 incomplete at snapshot; validation and test counts differ',fontsize=14)
    fig.savefig(OUT/'dynamics.png',dpi=180);fig.savefig(OUT/'dynamics.pdf')

if __name__=='__main__':main()
