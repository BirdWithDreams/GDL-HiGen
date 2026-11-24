import json,subprocess,sys
from pathlib import Path
from datetime import datetime,timezone
stage=Path(__file__).resolve().parent;source=stage/'source';case=sys.argv[1]
assert case in ('scratch','recovery') and (stage/'prepared.json').exists()
receipt=stage/f'submission-{case}.json';assert not receipt.exists()
logs=stage/'logs';logs.mkdir(exist_ok=True)
command=['sbatch','--parsable',f'--chdir={source}',f'--job-name=entropy-pair',
    f'--output={logs}/%j.out',f'--error={logs}/%j.err','--account=team','--qos=normal',
    '--partition=blas','--gres=gpu:2g:1','--ntasks=1','--cpus-per-task=6','--mem=24G','--time=02:00:00',
    '--container-image=/slurm/containers/massif-uv.sqsh',f'--container-workdir={source}','launch.sbatch',case]
record={'state':'SUBMITTING','utc':datetime.now(timezone.utc).isoformat(),'command':command}
receipt.write_text(json.dumps(record,indent=2))
result=subprocess.run(command,text=True,capture_output=True)
record.update(stdout=result.stdout,stderr=result.stderr,returncode=result.returncode,state='SUBMITTED' if result.returncode==0 else 'REJECTED')
if result.returncode==0:
    job=result.stdout.strip().split(';')[0];assert job.isdigit();record['job_id']=job
receipt.write_text(json.dumps(record,indent=2));print(json.dumps(record));raise SystemExit(result.returncode)
