import hashlib,json,shutil
from pathlib import Path
stage=Path(__file__).resolve().parent
old=stage.parent/'lookup-fixed-96000-20261112/source'
source=stage/'source';source.mkdir(exist_ok=False)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
manifest=json.loads((old/'deployment_manifest.json').read_text())
for name,expected in manifest['files'].items():
    src,dst=old/name,source/name
    assert dst.resolve().is_relative_to(source.resolve()) and sha(src)==expected
    dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
transfer=json.loads((stage/'transfer_manifest.json').read_text())
for name,expected in transfer.items():assert sha(stage/name)==expected,name
for name in ('run_study.py','mixture_intervention.py','launch_pair.py','launch.sbatch','PROTOCOL.md'):
    shutil.copy2(stage/name,source/name)
files={str(p.relative_to(source)):sha(p) for p in source.rglob('*') if p.is_file()}
(source/'deployment_manifest.json').write_text(json.dumps({'files':files,'baseline':str(old),'transfer':transfer},indent=2))
starts=source/'starts';starts.mkdir()
sources={'scratch':('lookup-pair-20261111',0),'recovery':('lookup-pair-4800-20261112',4800)}
provenance={}
for case,(folder,step) in sources.items():
    root=stage.parent/folder/'source/results'
    src=root/'corrected'/f'step_{step:09d}.pth';dst=starts/f'{case}.pth'
    shutil.copy2(src,dst);assert sha(src)==sha(dst)
    shutil.copy2(root/'matching'/f'corrected-{step:06d}.json',starts/f'{case}-matching.json')
    provenance[case]={'step':step,'source':str(src),'checkpoint_sha256':sha(src)}
(stage/'prepared.json').write_text(json.dumps({'source':str(source),'files':len(files),'starts':provenance},indent=2))
print((stage/'prepared.json').read_text())
