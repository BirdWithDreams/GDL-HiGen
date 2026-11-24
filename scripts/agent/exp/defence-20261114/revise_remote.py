import subprocess,json,hashlib,shutil
from pathlib import Path
stage=Path(__file__).resolve().parent;source=stage/'source'
r=subprocess.check_output(['sacct','-j','75041','--format=State','-n'],text=True);assert 'RUNNING' not in r and 'PENDING' not in r,r
for name,expected in json.loads((stage/'transfer_manifest.json').read_text()).items():
 assert hashlib.sha256((stage/name).read_bytes()).hexdigest()==expected,name
 if name.endswith(('.py','.sbatch','.md')):shutil.copy2(stage/name,source/name)
if not (stage/'data_audit.json').exists() and (stage/'data').exists():
 assert (stage/'data').resolve().parent==stage.resolve()
 (stage/'data').rename(stage/'data-incomplete-75041')
files={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file() and p.name!='deployment_manifest.json' and '__pycache__' not in p.parts and 'results' not in p.parts}
(source/'deployment_manifest.json').write_text(json.dumps({'files':files},indent=2))
print('VERIFIED UPDATED SOURCE',len(files))
