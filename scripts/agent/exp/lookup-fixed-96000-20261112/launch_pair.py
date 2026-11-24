import hashlib,json,os,sys
from pathlib import Path
root=Path.cwd()
for name,sha in json.loads((root/'deployment_manifest.json').read_text())['files'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sha,name
print('FROZEN_SOURCE_VERIFIED',flush=True)
os.execv(sys.executable,[sys.executable,'-u','run_lookup_pair.py','--arm','corrected','--no-peer','--steps','96000','--output',str(root/'results'),'--data','/home/zhuraa/projects/GDL-HiGen/data/scaling-v1/small'])
