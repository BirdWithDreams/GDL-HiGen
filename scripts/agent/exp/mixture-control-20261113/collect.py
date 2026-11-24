import json,hashlib
from pathlib import Path
from datetime import datetime,timezone
import wandb
stage=Path(__file__).resolve().parent
root=stage/'source/results'
api=wandb.Api(timeout=60)
runs=list(api.runs('zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility',filters={'group':'mixture-control-20261113'}))
output={'utc':datetime.now(timezone.utc).isoformat(),'runs':{},'matching':{}}
for r in runs:
 case,arm=r.config['case'],r.config['treatment'];d=root/case/arm
 def read(p):return json.loads(p.read_text()) if p.exists() else None
 output['runs'][case+'/'+arm]={'url':r.url,'id':r.id,'state':r.state,'config':dict(r.config),'summary':dict(r.summary),
  'history':list(r.scan_history(page_size=1000)),'preflight':read(d/'preflight.json'),'latest':read(d/'latest.json'),
  'complete':read(d/'complete.json'),'diagnostics':{p.name:read(p) for p in (d/'diagnostics').glob('*.json')},
  'evaluations':{p.parent.name:read(p) for p in (d/'evaluations').glob('step_*/metrics.json')},
  'files':[{'name':f.name,'size':f.size} for f in r.files()]}
for case in ('scratch','recovery'):
 matches={}
 for p in sorted((root/case/'matching').glob('control-*.json')):
  peer=p.with_name(p.name.replace('control-','penalty-'));matches[p.stem.split('-')[-1]]=json.loads(p.read_text())==json.loads(peer.read_text()) if peer.exists() else None
 output['matching'][case]=matches
(stage/'snapshot.json').write_text(json.dumps(output,indent=2,allow_nan=False))
print(json.dumps({'runs':{k:{'state':v['state'],'step':v['summary'].get('step'),'validation':v['summary'].get('loss/validation'),'effective':v['summary'].get('mixture/validation_effective'),'url':v['url']} for k,v in output['runs'].items()},'matching_counts':{k:len(v) for k,v in output['matching'].items()}},indent=2))
