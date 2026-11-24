import json
from pathlib import Path
from datetime import datetime,timezone
import wandb
root=Path(__file__).resolve().parent
r=wandb.Api(timeout=60).run('zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility/b87fa696')
d=root/'source/results/corrected'
metrics=[json.loads(p.read_text()) for p in sorted((d/'evaluations').glob('step_*/metrics.json'))]
x={'utc':datetime.now(timezone.utc).isoformat(),'id':r.id,'state':r.state,'summary':dict(r.summary),'config':dict(r.config),'history':list(r.scan_history(page_size=1000)),'evaluations':metrics,'files':[{'name':f.name,'size':f.size} for f in r.files()],'complete':json.loads((d/'complete.json').read_text())}
(root/'results-20261113.json').write_text(json.dumps(x,indent=2,allow_nan=False))
print(json.dumps({'state':r.state,'evaluations':len(metrics),'steps':[m['optimizer_step'] for m in metrics],'history_rows':len(x['history'])}))
