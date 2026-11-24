"""Record recoverable anchors, then stop only explicitly authorized job73651."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess

base = Path('/home/zhuraa/projects/GDL-HiGen')
stage = Path(__file__).resolve().parent
receipt = stage/'stopped_previous.json'
assert not receipt.exists(),'Stop receipt already exists; inspect state before retrying'
job = subprocess.check_output(['scontrol','show','job','73651'],text=True)
assert 'UserId=zhuraa(' in job and f'WorkDir={base}' in job
production = base/'exp/piz/73651/production'
queue = json.loads((production/'queue_state.json').read_text())
assert set(queue['active'])<= {'R5_R9','R10'},queue['active']
assert not queue['pending'],queue['pending']
anchors = {}
for worker in ('R5_R9','R10'):
    saved = json.loads((production/worker/'latest.json').read_text())
    checkpoint = Path(saved['checkpoint'])
    assert checkpoint.is_relative_to(production/worker) and checkpoint.is_file()
    anchors[worker] = {**saved,'bytes':checkpoint.stat().st_size,
                      'sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
record = {'utc':datetime.now(timezone.utc).isoformat(),'job_id':73651,
          'anchors':anchors,'queue_before':queue,'scheduler_before':job,'state':'STOPPING'}
receipt.write_text(json.dumps(record,indent=2))
result = subprocess.run(['scancel','73651'],capture_output=True,text=True)
record.update(state='CANCEL_REQUESTED' if result.returncode==0 else 'UNCONFIRMED',
              returncode=result.returncode,stderr=result.stderr)
receipt.write_text(json.dumps(record,indent=2))
print(json.dumps({'job':73651,'state':record['state'],'saved_steps':{k:v['optimizer_step'] for k,v in anchors.items()}}))
raise SystemExit(result.returncode)
