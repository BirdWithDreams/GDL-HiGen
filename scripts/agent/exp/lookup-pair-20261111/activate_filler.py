import hashlib
import json
from pathlib import Path
import subprocess

stage = Path(__file__).resolve().parent
source = stage/'source'
job = subprocess.check_output(['scontrol','show','job','74645'],text=True)
assert 'JobState=PENDING' in job and 'Reason=JobHeldUser' in job
expected = json.loads((stage/'transfer_manifest.json').read_text())
manifest = json.loads((source/'deployment_manifest.json').read_text())
for name in ('launch_pair.py','PROTOCOL.md'):
    assert hashlib.sha256((source/name).read_bytes()).hexdigest()==expected[name],name
    manifest['files'][name] = expected[name]
    manifest['transfer'][name] = expected[name]
for name,value in manifest['files'].items():
    assert hashlib.sha256((source/name).read_bytes()).hexdigest()==value,name
(source/'deployment_manifest.json').write_text(json.dumps(manifest,indent=2))
subprocess.run(['scontrol','update','JobId=74645','QOS=filler'],check=True)
subprocess.run(['scontrol','release','74645'],check=True)
after = subprocess.check_output(['scontrol','show','job','74645'],text=True)
(stage/'qos_adjustment.json').write_text(json.dumps({'job_id':74645,'qos':'filler','source_verified':True,'scheduler':after},indent=2))
print(after)
