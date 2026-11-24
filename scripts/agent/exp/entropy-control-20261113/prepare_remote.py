import hashlib,json,shutil
from pathlib import Path
stage=Path(__file__).resolve().parent
old=stage.parent/'mixture-control-20261113/source'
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
src=old/'results/scratch/penalty/step_000004800.pth';dst=starts/'recovery.pth'
expected='c86eacf49e9419c642acc4e5d7c1eef23da215c2b5fa6cbfafa894a391934c7b'
assert sha(src)==expected
shutil.copy2(src,dst);assert sha(dst)==expected
shutil.copy2(old/'results/scratch/matching/penalty-004800.json',starts/'recovery-matching.json')
(stage/'prepared.json').write_text(json.dumps({'source':str(source),'files':len(files),'starts':{'recovery':{'step':4800,'source':str(src),'checkpoint_sha256':expected}}},indent=2))
print((stage/'prepared.json').read_text())
