import os,sys,json,hashlib,subprocess,signal,time
from pathlib import Path
root=Path.cwd()
for name,expected in json.loads((root/'deployment_manifest.json').read_text())['files'].items():
 assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected,name
if not (root.parent/'data_audit.json').exists():subprocess.run([sys.executable,'-u','audit_data.py'],check=True)
gpus=os.environ['CUDA_VISIBLE_DEVICES'].split(',');assert len(gpus)==1,gpus
children=[]
def stop(*_):
 for child in children:
  if child.poll() is None:child.terminate()
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
for case in ('enzyme','Ego2','DD2'):
 out=root/'results'/case;out.mkdir(parents=True,exist_ok=True)
 saved=[{int(p.stem.split('_')[-1]) for p in (out/a).glob('step_*.pth')} for a in ['control','penalty']]
 align=0
 if all(saved):
  latest=[json.loads((out/a/'latest.json').read_text()) for a in ['control','penalty']]
  align=max(x['optimizer_step'] for x in latest)
  for arm in ['control','penalty']:
   for proof in (out/'matching').glob(f'{arm}-*.json'):
    if int(proof.stem.split('-')[-1])>=align:proof.rename(proof.with_suffix(f'.archived-{time.time_ns()}'))
 children=[];handles=[]
 try:
  for arm,gpu in zip(['control','penalty'],gpus*2):
   handle=(out/f'{arm}.log').open('a');handles.append(handle)
   env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,HIGEN_ALIGN_STEP=str(align))
   children.append(subprocess.Popen([sys.executable,'-u','run_study.py','--case',case,'--arm',arm],env=env,stdout=handle,stderr=subprocess.STDOUT))
  while any(c.poll() is None for c in children):
   if any(c.poll() not in (None,0) for c in children):raise RuntimeError(f'{case} worker failed; see logs')
   time.sleep(2)
  assert all(c.returncode==0 for c in children)
  print('PAIR_COMPLETE',case,flush=True)
 finally:
  stop()
  for c in children:
   try:c.wait(timeout=45)
   except subprocess.TimeoutExpired:c.kill()
  for h in handles:h.close()
