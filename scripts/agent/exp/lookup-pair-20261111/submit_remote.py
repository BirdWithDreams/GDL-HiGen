"""Single submit with durable receipt, no retries, named training job only."""
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime,timezone

stage = Path(__file__).resolve().parent
root = stage/'source'
qos = 'filler' if '--filler' in sys.argv else 'normal'
receipt = stage/('submission-filler.json' if qos=='filler' else 'submission.json')
assert (stage/'prepared.json').exists()
assert not receipt.exists(),'Submission receipt exists: reconcile it instead of resubmitting'
logs = stage/'logs'
logs.mkdir(exist_ok=True)
command = ['sbatch','--parsable',f'--chdir={root}','--job-name=higen-lookup-pair',
    f'--output={logs}/%j.out',f'--error={logs}/%j.err','--account=team',f'--qos={qos}',
    '--partition=blas','--gres=gpu:1g:1','--ntasks=1','--cpus-per-task=6','--mem=24G',
    '--time=04:00:00','--container-image=/slurm/containers/massif-uv.sqsh',
    f'--container-workdir={root}','launch.sbatch']
record = {'state':'SUBMITTING','utc':datetime.now(timezone.utc).isoformat(),'command':command}
receipt.write_text(json.dumps(record,indent=2))
result = subprocess.run(command,text=True,capture_output=True)
record.update(stdout=result.stdout,stderr=result.stderr,returncode=result.returncode)
record['state'] = 'SUBMITTED' if result.returncode==0 else 'REJECTED'
if result.returncode==0:
    job = result.stdout.strip().split(';')[0]
    assert job.isdigit(),result.stdout
    record['job_id'] = job
receipt.write_text(json.dumps(record,indent=2))
print(json.dumps(record))
raise SystemExit(result.returncode)
