import hashlib,json,shutil
from pathlib import Path
stage=Path(__file__).resolve().parent;old=stage.parent/'entropy-control-20261113/source';source=stage/'source';source.mkdir(exist_ok=False)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for name,expected in json.loads((old/'deployment_manifest.json').read_text())['files'].items():
    src=old/name;assert sha(src)==expected
    dst=source/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
for name,expected in json.loads((stage/'transfer_manifest.json').read_text()).items():
    assert sha(stage/name)==expected,name
    if name.endswith(('.py','.sbatch','.md')):shutil.copy2(stage/name,source/name)
files={str(p.relative_to(source)):sha(p) for p in source.rglob('*') if p.is_file() and p.name!='deployment_manifest.json'}
(source/'deployment_manifest.json').write_text(json.dumps({'files':files},indent=2))
(stage/'prepared.json').write_text(json.dumps({'files':len(files),'source':str(source)},indent=2))
print('PREPARED',len(files))
