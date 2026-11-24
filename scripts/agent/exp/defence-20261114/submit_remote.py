import json,subprocess
from pathlib import Path
from datetime import datetime,timezone
stage=Path(__file__).resolve().parent;source=stage/'source';receipt=stage/'submission-one-gpu.json';assert not receipt.exists()
logs=stage/'logs';logs.mkdir(exist_ok=True)
command=['sbatch','--parsable',f'--chdir={source}','--job-name=defence-three-datasets',f'--output={logs}/%j.out',f'--error={logs}/%j.err','--account=team','--qos=normal','--partition=blas','--gres=gpu:1g:1','--ntasks=1','--cpus-per-task=8','--mem=28G','--time=7-00:00:00','--container-image=/slurm/containers/massif-uv.sqsh',f'--container-workdir={source}','launch.sbatch']
record={'state':'SUBMITTING','utc':datetime.now(timezone.utc).isoformat(),'command':command};receipt.write_text(json.dumps(record,indent=2))
r=subprocess.run(command,capture_output=True,text=True);record.update(state='SUBMITTED' if r.returncode==0 else 'REJECTED',stdout=r.stdout,stderr=r.stderr,returncode=r.returncode)
if r.returncode==0:record['job_id']=r.stdout.strip().split(';')[0]
receipt.write_text(json.dumps(record,indent=2));print(json.dumps(record));raise SystemExit(r.returncode)
