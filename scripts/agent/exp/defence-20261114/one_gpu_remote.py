import hashlib,json,subprocess,shutil
from pathlib import Path
stage=Path(__file__).resolve().parent;source=stage/'source'
status=subprocess.check_output(['sacct','-j','75042','--format=State','-n'],text=True)
assert 'RUNNING' not in status and 'PENDING' not in status,status
for arm in ['control','penalty']:
 d=source/'results/enzyme'/arm
 archive=d/'before-one-gpu';archive.mkdir(exist_ok=False)
 for name in ['latest.json','state_latest.pth']:shutil.copy2(d/name,archive/name)
manifest=json.loads((source/'deployment_manifest.json').read_text())
for name in ['run_study.py','launch_all.py','submit_remote.py']:
 shutil.copy2(stage/name,source/name);manifest['files'][name]=hashlib.sha256((source/name).read_bytes()).hexdigest()
(source/'deployment_manifest.json').write_text(json.dumps(manifest,indent=2))
print('VERIFIED STOPPED; CHECKPOINTS ARCHIVED; UPDATED SINGLE GPU SOURCE')
