import json
from pathlib import Path
root=Path(__file__).resolve().parent
old=root.parent/'lookup-pair-20261111/source/results'
new=root/'source/results'
for arm in ('original','corrected'):
 a=json.loads((old/arm/'effective_configuration.json').read_text())
 b=json.loads((new/arm/'effective_configuration.json').read_text())
 changes=[]
 def compare(u,v,key=''):
  if isinstance(u,dict) and isinstance(v,dict):
   for k in sorted(u.keys()|v.keys()): compare(u.get(k),v.get(k),key+'.'+k)
  elif u!=v: changes.append({'key':key,'old':u,'new':v})
 compare(a,b)
 print(json.dumps({'arm':arm,'changes':changes}))
