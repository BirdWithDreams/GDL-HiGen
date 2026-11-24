import json
from pathlib import Path
import wandb
root=Path(__file__).resolve().parent/'source/results'
api=wandb.Api(timeout=30)
for arm,rid in [('original','8d7d589a'),('corrected','b87fa696')]:
    r=api.run('zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility/'+rid)
    latest=json.loads((root/arm/'latest.json').read_text())
    print(json.dumps({'arm':arm,'id':r.id,'state':r.state,'target':r.config.get('target_steps'),'complete':r.summary.get('complete'),'wandb_step':r.summary.get('step'),'checkpoint_step':latest['optimizer_step'],'validation':r.summary.get('loss/validation')}))
