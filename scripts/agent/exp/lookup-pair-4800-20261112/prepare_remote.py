"""File-only continuation staging, never modifies the baseline experiment."""
import hashlib
import json
from pathlib import Path
import shutil

stage = Path(__file__).resolve().parent
old = stage.parent/'lookup-pair-20261111'/'source'
source = stage/'source'
source.mkdir(exist_ok=False)
manifest = json.loads((old/'deployment_manifest.json').read_text())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
for name,expected in manifest['files'].items():
    src,dst = old/name,source/name
    assert dst.resolve().is_relative_to(source.resolve())
    assert sha(src)==expected,name
    dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(src,dst)
transfer=json.loads((stage/'transfer_manifest.json').read_text())
for name,expected in transfer.items():
    assert sha(stage/name)==expected,name
for name in ('run_lookup_pair.py','launch_pair.py','launch.sbatch','PROTOCOL.md'):
    shutil.copy2(stage/name,source/name)
files={str(p.relative_to(source)):sha(p) for p in source.rglob('*') if p.is_file()}
(source/'deployment_manifest.json').write_text(json.dumps({'files':files,'baseline':str(old),'transfer':transfer},indent=2))
provenance={}
for arm,run_id in [('original','8d7d589a'),('corrected','b87fa696')]:
    origin=old/'results'/arm
    dst=source/'results'/arm
    dst.mkdir(parents=True)
    latest=json.loads((origin/'latest.json').read_text())
    assert latest['optimizer_step']==1280 and latest['run_id']==run_id
    src=Path(latest['checkpoint'])
    checkpoint=dst/src.name
    shutil.copy2(src,checkpoint)
    assert sha(src)==sha(checkpoint)
    provenance[arm]={'source':str(src),'sha256':sha(src),'run_id':run_id,'step':1280}
    latest['checkpoint']=str(checkpoint)
    (dst/'latest.json').write_text(json.dumps(latest))
    matching=source/'results'/'baseline_matching'
    matching.mkdir(exist_ok=True)
    shutil.copy2(old/'results'/'matching'/f'{arm}-001280.json',matching/f'{arm}-001280.json')
(stage/'prepared.json').write_text(json.dumps({'source':str(source),'verified_files':len(files),'checkpoints':provenance},indent=2))
print((stage/'prepared.json').read_text())
