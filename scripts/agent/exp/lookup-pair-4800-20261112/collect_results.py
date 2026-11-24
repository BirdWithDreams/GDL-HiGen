import json
from pathlib import Path
from datetime import datetime,timezone
import wandb

root=Path(__file__).resolve().parent
results=root/'source/results'
api=wandb.Api(timeout=60)
runs=list(api.runs('zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility',
                  filters={'group':'sbm-lookup-pair-seed1234-20261111'}))
output={'utc':datetime.now(timezone.utc).isoformat(),'runs':{},'matching':{}}
for run in runs:
    arm=run.config['lookup']
    directory=results/arm
    history=list(run.scan_history(page_size=1000))
    metrics=json.loads((directory/'evaluations/step_000004800/metrics.json').read_text())
    output['runs'][arm]={'id':run.id,'url':run.url,'state':run.state,'config':dict(run.config),
        'summary':dict(run.summary),'history':history,'metrics':metrics,
        'early':{str(step):json.loads((directory/f'validation_{step:06d}.json').read_text()) for step in (1920,2560,3200,3840,4480)},
        'complete':json.loads((directory/'complete.json').read_text()),
        'files':[{'name':f.name,'size':f.size} for f in run.files()],
        'resume_verification':json.loads((directory/'resume_verified_001280.json').read_text())}
for step in range(1280,4801,64):
    proofs=[json.loads((results/'matching'/f'{arm}-{step:06d}.json').read_text()) for arm in ('original','corrected')]
    output['matching'][str(step)]=proofs[0]==proofs[1]
(root/'results-20261112.json').write_text(json.dumps(output,indent=2,allow_nan=False))
print(json.dumps({'runs':{a:{'id':r['id'],'state':r['state'],'history_rows':len(r['history']),
                            'final':{k:v for k,v in r['summary'].items() if k.startswith(('loss/','mmd/'))}}
                          for a,r in output['runs'].items()},'all_matching':all(output['matching'].values())},indent=2))
