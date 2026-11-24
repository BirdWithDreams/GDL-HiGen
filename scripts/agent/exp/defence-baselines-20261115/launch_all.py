import hashlib,json,subprocess,signal,sys,time,os
from pathlib import Path
root=Path.cwd()
for n,h in json.loads((root/'deployment_manifest.json').read_text())['files'].items():assert hashlib.sha256((root/n).read_bytes()).hexdigest()==h,n
assert len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))==1
subprocess.run([sys.executable,'-u','verify_orca.py'],check=True)
children=[];handles=[]
def stop(*_):
 for c in children:
  if c.poll() is None:c.terminate()
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
try:
 for case in ['Ego2','DD2']:
  d=root/'results'/case;d.mkdir(parents=True,exist_ok=True)
  h=(d/'control.log').open('a');handles.append(h)
  children.append(subprocess.Popen([sys.executable,'-u','run_study.py','--case',case,'--arm','control'],stdout=h,stderr=subprocess.STDOUT))
 while any(c.poll() is None for c in children):
  if any(c.poll() not in (None,0) for c in children):raise RuntimeError('Baseline worker failed; inspect logs')
  time.sleep(2)
 assert all(c.returncode==0 for c in children)
finally:
 stop()
 for c in children:
  try:c.wait(timeout=45)
  except subprocess.TimeoutExpired:c.kill()
 for h in handles:h.close()
