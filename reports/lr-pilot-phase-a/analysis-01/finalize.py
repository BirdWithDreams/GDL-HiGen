"""Derive paired deltas and final inventory from already saved analysis records."""
from pathlib import Path
import csv,hashlib,json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]

def main():
    if (HERE/'final-verification.json').exists():raise FileExistsError('Preserve completed analysis')
    result=json.loads((HERE/'results.json').read_text());rows=[]
    for step in [1000,2500,5000]:
        a,b=[next(x for x in result['generation'] if x['candidate']==c and x['step']==step) for c in ['A','B']]
        rows.append(dict(step=step,**{k+'_B_minus_A':b[k]-a[k] for k in ['degree_mmd2','clustering_mmd2','nodes_mean','nodes_w1','density_mean','density_w1','mean_degree_mean','mean_clustering_mean','triangles_mean','exact_topology_classes']}))
    with (HERE/'paired-checkpoint-deltas.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    guard=json.loads((HERE/'inputs-sha256.json').read_text())
    changed=[f for f,h in guard.items() if hashlib.sha256((ROOT/f).read_bytes()).hexdigest()!=h];assert not changed
    pngs=sorted(p.name for p in HERE.glob('*.png'));assert len(pngs)==7
    assert all((HERE/p.replace('.png','.pdf')).exists() for p in pngs)
    assert not result['missing']
    (HERE/'final-verification.json').write_text(json.dumps(dict(input_files_checked=len(guard),historical_files_changed=changed,missing_checkpoint_evaluations=[],png_figures=pngs,pdf_figures=len(pngs),report_exists=(HERE/'REPORT.md').exists(),training_updates=0,generated_graphs=0,new_evaluations=0),indent=2)+'\n')

if __name__=='__main__':main()
