"""Kernel definiteness diagnostics; preserve all original settings and artifacts."""
import argparse
import json
from pathlib import Path

import audit
import networkx as nx
import numpy as np
from scipy.spatial.distance import cdist


def gram_diagnostic(graphs, label):
    rows = []
    f = [audit.features(audit.binary_projection(g)) for g in graphs]
    for kind in ('degree', 'clustering'):
        hist = [r[kind+'_hist'] for r in f]
        width = max(map(len,hist))
        z = np.stack([np.pad(v,(0,width-len(v))) for v in hist])
        k = np.exp(-0.5*(cdist(z,z,'cityblock')/2)**2)
        eig = np.linalg.eigvalsh(k)
        rows.append(dict(**label,kind=kind,samples=len(f),minimum_eigenvalue=float(eig.min()),
                         negative_eigenvalues_below_minus_1e_minus9=int(sum(eig < -1e-9))))
    return rows


def main(results):
    # Exact graph-realizable counterexample, not replacement research samples.
    a=nx.Graph();a.add_nodes_from(range(4));a.add_edge(2,3)
    b=nx.complete_graph(4);b.remove_edge(0,1)
    c=nx.Graph();c.add_nodes_from(range(6));c.add_edges_from([(0,1),(1,2),(2,0)])
    d=nx.cycle_graph(4);d.add_edges_from((i,i+4) for i in range(4))
    value=audit.histogram_mmd([a,b],[c,d],'degree')
    analytic=1+np.exp(-.5)-2*np.exp(-.125)
    assert abs(value-analytic)<1e-12 and value < -.15
    witness={'purpose':'Mathematical kernel diagnostic only; never inserted into model or reference results',
             'graphs':[{'nodes':len(g),'edges':list(g.edges()),'degree_histogram':nx.degree_histogram(g)} for g in [a,b,c,d]],
             'normalized_histograms':[[.5,.5,0,0],[0,0,.5,.5],[.5,0,.5,0],[0,.5,0,.5]],
             'sets':'real=[a,b]; comparison=[c,d]', 'original_helper_biased_degree_mmd2':value,
             'analytic':'1 + exp(-1/2) - 2*exp(-1/8)',
             'implication':'Squared-TV Gaussian is not positive semidefinite in general; even its biased V-statistic can be negative.'}
    audit.write_json(results/'kernel-counterexample.json',witness)
    cohorts={name:audit.load(audit.ROOT/path/'raw_graphs.pickle') for name,path in audit.DATASETS.items()}
    manifests={name:audit.read_json(audit.ROOT/path/'manifest.json') for name,path in audit.DATASETS.items()}
    rows=[];actual_negative=[]
    for name,graphs in cohorts.items():
        rows.extend(gram_diagnostic(graphs,dict(dataset=name,id='source-cohort',scope='source')))
    for line in (results/'runs.jsonl').read_text().splitlines():
        r=json.loads(line);ds=r['dataset'];raw=cohorts[ds]
        real=[raw[i] for i in manifests[ds]['splits']['test']]
        generated=[g[-1] for g in audit.load(audit.ROOT/r['generated'])]
        rows.extend(gram_diagnostic(real+generated,dict(dataset=ds,id=r['id'],scope='higen')))
    for ds in cohorts:
        raw=cohorts[ds];real=[raw[i] for i in manifests[ds]['splits']['test']]
        for p in sorted((results/'baselines'/ds).glob('*.pickle.xz')):
            rows.extend(gram_diagnostic(real+audit.load(p),dict(dataset=ds,id=p.stem,scope='baseline')))
        train=[raw[i] for i in manifests[ds]['splits']['train']]
        for p in sorted((results/'calibration').glob(ds+'-*.json')):
            r=json.loads(p.read_text())
            reference=real if r['reference_training_positions'] is None else [train[i] for i in r['reference_training_positions']]
            comparison=[train[i] for i in r['generated_training_positions']]
            # Negative biased scores in actual source comparisons are checked with the ORIGINAL helper.
            for kind in ('degree','clustering'):
                if r['metrics']['mmd2_'+kind] < -1e-10:
                    reproduced=audit.histogram_mmd(reference,comparison,kind)
                    assert abs(reproduced-r['metrics']['mmd2_'+kind])<1e-12
                    actual_negative.append(dict(id=r['id'],dataset=ds,kind=kind,value=reproduced))
            rows.extend(gram_diagnostic(reference+comparison,dict(dataset=ds,id=r['id'],scope='calibration')))
    audit.write_csv(results/'kernel-gram-diagnostics.csv',rows)
    summary=dict(total_gram_matrices=len(rows),negative_gram_matrices=sum(r['minimum_eigenvalue'] < -1e-9 for r in rows),
                 minimum_eigenvalue=min(r['minimum_eigenvalue'] for r in rows),
                 actual_negative_biased_comparisons=actual_negative,
                 counterexample_value=value,
                 by_kind={kind:dict(count=sum(r['kind']==kind for r in rows),
                    negative=sum(r['kind']==kind and r['minimum_eigenvalue'] < -1e-9 for r in rows),
                    minimum=min(r['minimum_eigenvalue'] for r in rows if r['kind']==kind)) for kind in ['degree','clustering']},
                 interpretation='Negative eigenvalues invalidate a general RKHS/MMD-distance interpretation. Positive historical scores remain reproducible kernel discrepancies. No kernel replacement or clipping performed.')
    audit.write_json(results/'kernel-summary.json',summary)
    changed=[p for p,h in audit.GUARDS.items() if audit.sha(audit.ROOT/p)!=h]
    assert not changed
    audit.write_json(results/'kernel-integrity.json',dict(guarded_files=audit.GUARDS,all_inputs_unchanged=True,
                                                        script_sha256=audit.sha(Path(__file__))))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',default=str(audit.HERE/'results-v2'))
    args=parser.parse_args();target=Path(args.results).resolve()
    if not target.is_relative_to(audit.HERE):parser.error('Output must be inside evaluation-audit')
    main(target)
