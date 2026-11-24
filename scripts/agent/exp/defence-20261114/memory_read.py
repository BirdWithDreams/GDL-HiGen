import wandb,json
api=wandb.Api(timeout=60)
for id in ['61782b27','c37690f1']:
 r=api.run('zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility/'+id)
 rows=r.history(stream='system',samples=2000,pandas=False)
 keys=sorted({k for x in rows for k in x if 'memory' in k.lower() or 'gpu' in k.lower()})
 out={}
 for k in keys:
  v=[x[k] for x in rows if isinstance(x.get(k),(int,float))]
  if v:out[k]={'min':min(v),'max':max(v),'mean':sum(v)/len(v),'n':len(v)}
 print(id,json.dumps(out))
