"""Lightweight file-only staging; preserves all existing experiment outputs."""
import hashlib
import json
from pathlib import Path,PureWindowsPath
import shutil
import tarfile

base = Path('/home/zhuraa/projects/GDL-HiGen')
stage = Path(__file__).resolve().parent
source = stage/'source'
source.mkdir(exist_ok=False)
original = json.loads((base/'source_manifest.json').read_text())
assert hashlib.sha256((base/'source_bundle.tar.gz').read_bytes()).hexdigest()==original['archive_sha256']
shutil.copy2(base/'source_bundle.tar.gz',stage/'base_source_bundle.tar.gz')
with tarfile.open(base/'source_bundle.tar.gz') as archive:
    for member in archive.getmembers():
        resolved = (source/member.name).resolve()
        assert resolved.is_relative_to(source.resolve()) and not (member.issym() or member.islnk())
    archive.extractall(source,filter='data')
for filename,expected in original['files'].items():
    file = source/Path(*PureWindowsPath(filename).parts)
    assert hashlib.sha256(file.read_bytes()).hexdigest()==expected,str(file)
names = ['run_lookup_pair.py','launch_pair.py','launch.sbatch','PROTOCOL.md']
transfer = json.loads((stage/'transfer_manifest.json').read_text())
for name in names:
    assert hashlib.sha256((stage/name).read_bytes()).hexdigest()==transfer[name],name
    shutil.copy2(stage/name,source/name)
files = {str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}
manifest = {'base_archive_sha256':original['archive_sha256'],'files':files,'transfer':transfer}
(source/'deployment_manifest.json').write_text(json.dumps(manifest,indent=2))
(stage/'prepared.json').write_text(json.dumps({'source':str(source),'verified_files':len(files)},indent=2))
print(json.dumps({'source':str(source),'verified_files':len(files)}))
