"""Additional read-only optimizer/checkpoint diagnostics; no model instantiation."""
from pathlib import Path
import csv,json,torch
O=Path(__file__).resolve().parent;ROOT=O.parents[2];M=json.load(open(ROOT/'configs/main_v1/matrix.json'));rows=[];issues=[]
for job in M['jobs']:
 run=ROOT/job['run_dir'];initial=json.load(open(run/'initialization.json'))['materialized_before_updates']['initialized_trainable_parameters']
 for step in [5000,10000,15000]:
  s=torch.load(run/f'checkpoints/step_{step:08d}.pt',map_location='cpu',weights_only=False)
  opt=[v for item in s['optimizer']['state'].values() for v in item.values() if torch.is_tensor(v)]
  finite=all(torch.isfinite(t).all().item() for t in opt)
  rows.append(dict(job=job['job'],condition=job['condition'],step=step,initialized_trainable_parameters=s['parameters']['initialized_trainable_parameters'],optimizer_tensors=len(opt),optimizer_finite=finite,adam_lr=s['optimizer']['param_groups'][0]['lr'],scheduler_step=s['scheduler']['completed'],sampler_cursor=s['sampler'].get('cursor')))
  if not finite or s['parameters']['initialized_trainable_parameters']!=initial:issues.append(rows[-1])
with (O/'checkpoint_diagnostics.csv').open('w',newline='') as f:w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
(O/'checkpoint-verification.json').write_text(json.dumps(dict(checkpoints=len(rows),issues=issues),indent=2)+'\n')
print('Checked',len(rows),'optimizer states; issues:',issues)
