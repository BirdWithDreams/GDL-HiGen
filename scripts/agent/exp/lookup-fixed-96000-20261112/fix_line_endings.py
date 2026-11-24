from pathlib import Path
import json,hashlib,shutil
stage=Path(__file__).resolve().parent
receipt=stage/'submission.json'
assert json.loads(receipt.read_text())['state']=='REJECTED'
assert not json.loads(receipt.read_text()).get('job_id')
for root,manifest in [(stage,'transfer_manifest.json'),(stage/'source','deployment_manifest.json')]:
    p=root/'launch.sbatch'
    p.write_bytes((stage/'launch.sbatch').read_bytes().replace(b'\r\n',b'\n'))
    m=json.loads((root/manifest).read_text())
    target=m['files'] if 'files' in m else m
    target['launch.sbatch']=hashlib.sha256(p.read_bytes()).hexdigest()
    if 'transfer' in m:m['transfer']['launch.sbatch']=target['launch.sbatch']
    (root/manifest).write_text(json.dumps(m,indent=2))
receipt.rename(stage/'submission-rejected-crlf.json')
print('Line endings fixed; rejected receipt preserved; no prior job created')
