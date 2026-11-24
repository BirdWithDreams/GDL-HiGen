"""Read existing Piz records only; emit a bounded evidence snapshot."""
import json,hashlib,datetime,subprocess
from pathlib import Path
root=Path.home()/'projects/GDL-HiGen'
prod=root/'exp/piz/73651/production'
result={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'scheduler':subprocess.check_output(['sacct','-X','-nP','-j','73651','-o','JobID,State,Elapsed,ExitCode'],text=True).strip(),
    'queue':json.loads((prod/'queue_state.json').read_text()),'runs':{},
    'source_hashes':{p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in ['model_higen.py','utils/higen_data.py','utils/sbm_monitor.py','run_sbm_suite.py','utils/sbm_steps.py']}}
for name in ['R1','R2','R5','R9','R10']:
    worker=prod/('R5_R9' if name in ['R5','R9'] else name)
    phase=worker/name
    rows=[]
    for line in (phase/'history.jsonl').read_text().splitlines():
        try: rows.append(json.loads(line))
        except json.JSONDecodeError: pass
    evals=[r for r in rows if 'validation/nll' in r]
    training=[{k:r[k] for k in r if k in ['optimizer_step','baseline_epoch','dataset_epoch','source_graphs_seen','train/nll','train/leaf_community_nll','train/coarse_community_nll','train/leaf_bipart_nll']} for r in rows if 'train/nll' in r]
    item={'latest':json.loads((worker/'latest.json').read_text()),'evaluation_history':evals,'training_history':training,
          'training_yaml':(worker/'training.yaml').read_text()}
    item['saved_metrics']={}
    for row in [min(evals,key=lambda x:x['validation/nll']),evals[-1]]:
        step=row['optimizer_step'];which='R5' if name=='R9' and step==96000 else name
        path=worker/which/'evaluations'/f'step_{step:09d}'/'metrics.json'
        if path.is_file():
            data=json.loads(path.read_text())
            item['saved_metrics'][str(step)]={k:v for k,v in data.items() if k not in ['replicates']}
    if (phase/'selection.json').exists():item['selection']=json.loads((phase/'selection.json').read_text())
    result['runs'][name]=item
print(json.dumps(result,allow_nan=False))
