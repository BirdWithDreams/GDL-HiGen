import wandb,json
from pathlib import Path
stage=Path(__file__).resolve().parent;api=wandb.Api(timeout=60)
for case in ['Ego2','DD2']:
 d=stage/'source/results'/case/'control'
 if not (d/'wandb.json').exists():print(case,'initializing');continue
 w=json.loads((d/'wandb.json').read_text());r=api.run('zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility/'+w['run_id'])
 print(case,json.dumps({'url':w['url'],'state':r.state,'usage':r.config['usage_lambda'],'entropy':r.config['entropy_beta'],'summary':{k:v for k,v in r.summary.items() if k.startswith(('memory/','loss/train','step','epoch'))}}))
