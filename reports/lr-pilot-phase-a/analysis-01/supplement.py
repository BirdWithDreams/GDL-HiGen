"""Additional checks and descriptive summaries of saved records, no evaluation."""
from pathlib import Path
from collections import Counter
import csv,hashlib,json
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def main():
    out=HERE/'supplement.json'
    if out.exists():raise FileExistsError(out)
    result={};weights=[];events=[]
    for c in ['A','B']:
        folder=ROOT/f'exp/protocol-engineering/lr-phase-a-ws0-{c.lower()}'
        identity=load(folder/'identity.json');binding=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        with (folder/'history.csv').open() as f:h=list(csv.DictReader(f))
        loss=np.array([float(r['train_loss']) for r in h]);rolling=np.convolve(loss,np.ones(250)/250,'valid')
        first=int(np.flatnonzero(rolling<.65)[0])+250 if (rolling<.65).any() else None
        result[c]={'first_update_trailing_250_loss_below_0_65':first,'weight_statistics':{}}
        for row in h:
            if float(row['gradient_norm_pre_clip'])>10:events.append(dict(candidate=c,step=int(row['optimizer_step']),gradient=float(row['gradient_norm_pre_clip']),train_loss=float(row['train_loss'])))
        for step in [1000,2500,5000]:
            d=folder/f'generation-step-{step:08d}';p=load(d/'provenance.json');e=load(d/'validation-evaluation/metrics.json');s=load(d/'sampling.json')
            assert p['run_identity_sha256']==binding
            assert e['sample_provenance']==p and e['sample_provenance_sha256']==digest(d/'provenance.json')
            assert s['inference_policy']==identity['numerics']
            for i,row in enumerate(e['metrics']['weight_diagnostics']):weights.append(dict(candidate=c,step=step,sample=i,**row))
            result[c]['weight_statistics'][step]={k:dict(Counter(str(w[k]) for w in e['metrics']['weight_diagnostics'])) for k in ['weighted_mass','maximum_weight','binary_edges']}
    with (HERE/'validation-history.csv').open() as f:v=list(csv.DictReader(f))
    aa=[float(r['calibrated_loss']) for r in v if r['candidate']=='A'];bb=[float(r['calibrated_loss']) for r in v if r['candidate']=='B']
    result['validation_A_lower_checks']=sum(a<b for a,b in zip(aa,bb));result['validation_B_lower_checks']=sum(b<a for a,b in zip(aa,bb))
    for name,rows in [('saved-weight-diagnostics',weights),('gradient-spike-events',events)]:
        with (HERE/(name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    result['run_identity_and_evaluation_provenance_verified']=True
    guard=load(HERE/'inputs-sha256.json');assert all(digest(ROOT/p)==sha for p,sha in guard.items())
    result['all_input_files_still_unchanged']=True;result['script_sha256']=digest(__file__)
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
