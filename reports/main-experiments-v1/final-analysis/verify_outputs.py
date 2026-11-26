"""Read-only final QA of report links, statistics, figures and input stability."""
from pathlib import Path
import csv,hashlib,json,math,re
import numpy as np
from PIL import Image
O=Path(__file__).resolve().parent;ROOT=O.parents[2]
D=json.loads((O/'analysis-data.json').read_text());R=D['records'];issues=[];checked=0
for r in R['aggregate']:
 vals=[x.get(r['metric']) for x in R['rows'] if (x['condition'],x['split'],x['step'])==(r['condition'],r['split'],r['step'])]
 vals=[v for v in vals if isinstance(v,(float,int)) and math.isfinite(v)]
 if len(vals)==3:
  checked+=1
  if abs(r['mean']-np.mean(vals))>1e-10 or abs(r['sample_sd']-np.std(vals,ddof=1))>1e-10:issues.append('Aggregate mismatch: '+str(r))
for r in R['paired_B_minus_A']:
 a=next(x for x in R['rows'] if x['condition']=='imdb-a' and (x['seed'],x['step'],x['split'])==(r['seed'],r['step'],r['split']))
 b=next(x for x in R['rows'] if x['condition']=='imdb-b' and (x['seed'],x['step'],x['split'])==(r['seed'],r['step'],r['split']))
 for k,v in r.items():
  if k not in ['seed','step','split'] and v is not None:
   checked+=1
   if abs(v-(b[k]-a[k]))>1e-10:issues.append('Pair mismatch '+k)
links=0
for p in O.glob('*.md'):
 for link in re.findall(r'\]\(([^)]+)\)',p.read_text()):
  if link.startswith(('http:','https:','#')):continue
  links+=1
  if not (p.parent/link.split('#')[0]).exists():issues.append('Broken link '+str(p.name)+': '+link)
figs=[]
for p in sorted((O/'figures').glob('*.png')):
 with Image.open(p) as image:image.verify()
 pdf=p.with_suffix('.pdf')
 if not pdf.exists() or not pdf.read_bytes().startswith(b'%PDF-'):issues.append('Missing/invalid PDF '+str(pdf))
 figs.append(p.name)
if len(figs)!=11:issues.append('Expected11 figure pairs')
inputs=json.loads((O/'input-sha256.json').read_text());changed=[]
for name,digest in inputs.items():
 if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:changed.append(name)
if changed:issues.append('Inputs changed: '+str(changed))
for file,count in [('primary_per_seed.csv',18),('per_seed_all.csv',72),('generated_per_graph.csv',3240),('rq2_pair_controls.csv',3),('checkpoint_diagnostics.csv',54)]:
 with (O/file).open() as f:rows=list(csv.DictReader(f))
 if len(rows)!=count:issues.append('Unexpected row count '+file)
result=dict(aggregate_and_pair_checks=checked,local_links_checked=links,figure_pairs=len(figs),input_files_checked=len(inputs),changed_inputs=changed,issues=issues,visual_QA='Figures01,03,06,08 reviewed visually; all11 PNG/PDF pairs checked',scope='No scientific model or evaluation execution')
(O/'output-quality.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2));assert not issues
