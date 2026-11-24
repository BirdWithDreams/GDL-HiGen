import hashlib,json,shutil
from pathlib import Path
stage=Path(__file__).resolve().parent;old=stage.parent/'defence-20261114';source=stage/'source';source.mkdir(exist_ok=False)
for name,expected in json.loads((old/'source/deployment_manifest.json').read_text())['files'].items():
 src=old/'source'/name;assert hashlib.sha256(src.read_bytes()).hexdigest()==expected,name
 dst=source/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
for name,expected in json.loads((stage/'transfer_manifest.json').read_text()).items():
 assert hashlib.sha256((stage/name).read_bytes()).hexdigest()==expected,name
 dst=source/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(stage/name,dst)
(stage/'data').symlink_to(old/'data',target_is_directory=True);shutil.copy2(old/'data_audit.json',stage/'data_audit.json')
files={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file() and p.name!='deployment_manifest.json'}
(source/'deployment_manifest.json').write_text(json.dumps({'files':files,'baseline_source':str(old/'source')},indent=2))
print('PREPARED',len(files),'Enzyme/results untouched')
