import json
import wandb
entity = 'zhuraa-usi-universit-della-svizzera-italiana'
project = 'higen-reproducibility'
api = wandb.Api(timeout=30)
assert api.project(project,entity=entity).name == project
runs = api.runs(f'{entity}/{project}',filters={'group':'sbm-lookup-pair-seed1234-20261111'})
print(json.dumps({'project_verified':True,'runs':[{'id':r.id,'name':r.name,'state':r.state} for r in runs]}))
