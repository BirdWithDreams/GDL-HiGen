import hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
root=Path.cwd();case=sys.argv[1]
assert case in ('scratch','recovery')
for name,sha in json.loads((root/'deployment_manifest.json').read_text())['files'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sha,name
output=root/'results'/case;output.mkdir(parents=True,exist_ok=True)
arms=['control','penalty'];children=[];handles=[]
def stop(*_):
    for child in children:
        if child.poll() is None:child.terminate()
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
saved=[{int(p.stem.split('_')[-1]) for p in (output/arm).glob('step_*.pth')} for arm in arms]
if all(saved):
    common=saved[0]&saved[1];assert common
    step=max(common)
    for arm in arms:
        latest=output/arm/'latest.json'
        record=json.loads(latest.read_text());record.update(checkpoint=str(output/arm/f'step_{step:09d}.pth'),optimizer_step=step)
        latest.write_text(json.dumps(record))
    print('COMMON_RESUME',case,step,flush=True)
try:
    for arm in arms:
        handle=(output/f'{arm}.log').open('a');handles.append(handle)
        children.append(subprocess.Popen([sys.executable,'-u','run_study.py','--case',case,'--arm',arm],stdout=handle,stderr=subprocess.STDOUT))
    while any(child.poll() is None for child in children):
        if any(child.poll() not in (None,0) for child in children):
            stop();raise RuntimeError('Pair failed; inspect worker logs')
        time.sleep(2)
    assert all(child.returncode==0 for child in children)
    print('PAIR_COMPLETE',case,flush=True)
finally:
    stop()
    for child in children:
        try:child.wait(timeout=60)
        except subprocess.TimeoutExpired:child.kill()
    for h in handles:h.close()
