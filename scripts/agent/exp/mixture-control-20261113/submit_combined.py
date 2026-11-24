import json,subprocess
from pathlib import Path
from datetime import datetime,timezone
stage=Path(__file__).resolve().parent;source=stage/'source'
receipt=stage/'submission-combined.json'
assert not receipt.exists()
for case,target in [('recovery',5120),('scratch',4800)]:
    for arm in ['control','penalty']:
        directory=source/'results'/case/arm
        evaluation=directory/'evaluations'/f'step_{target:09d}'
        if evaluation.exists() and not (directory/'complete.json').exists():
            archive=directory/'interrupted_before_combined_job'
            archive.mkdir(exist_ok=True)
            evaluation.rename(archive/evaluation.name)
command=['sbatch','--parsable',f'--chdir={source}','--job-name=mixture-controlled-all',
    f'--output={stage}/logs/%j.out',f'--error={stage}/logs/%j.err','--account=team','--qos=normal',
    '--partition=blas','--gres=gpu:2g:1','--ntasks=1','--cpus-per-task=6','--mem=24G','--time=02:00:00',
    '--container-image=/slurm/containers/massif-uv.sqsh',f'--container-workdir={source}',str(stage/'launch_all.sbatch')]
record={'state':'SUBMITTING','utc':datetime.now(timezone.utc).isoformat(),'command':command,'replaces_jobs':[74992,74993],
        'policy':'All comparisons in one allocation; recovery then scratch, each matched pair concurrently.'}
receipt.write_text(json.dumps(record,indent=2))
result=subprocess.run(command,text=True,capture_output=True)
record.update(stdout=result.stdout,stderr=result.stderr,returncode=result.returncode,state='SUBMITTED' if result.returncode==0 else 'REJECTED')
if result.returncode==0:record['job_id']=result.stdout.strip().split(';')[0]
receipt.write_text(json.dumps(record,indent=2));print(json.dumps(record));raise SystemExit(result.returncode)
