import hashlib, json, os, signal, subprocess, sys, time
from pathlib import Path
root = Path('/home/zhuraa/projects/GDL-HiGen/exp/defence-baselines-20261115/source')
os.chdir(root)
for name, expected in json.loads((root/'deployment_manifest.json').read_text())['files'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest() == expected, name
assert len(os.environ['CUDA_VISIBLE_DEVICES'].split(',')) == 1
subprocess.run([sys.executable, '-u', 'verify_orca.py'], check=True)
child = None
stopping = False
def stop(signum, frame):
    global stopping
    stopping = True
    if child and child.poll() is None: child.send_signal(signal.SIGTERM)
signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
for case in ('Ego2', 'DD2'):
    if stopping: break
    folder = root/'results'/case/'control'
    latest = json.loads((folder/'latest.json').read_text())
    assert Path(latest['checkpoint']).is_file()
    print('START', case, latest['optimizer_step'], latest['run_id'], flush=True)
    with (root/'results'/case/'control.log').open('a') as log:
        child = subprocess.Popen([sys.executable, '-u', 'run_study.py', '--case', case, '--arm', 'control'], stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 80*3600
        while child.poll() is None and not stopping and time.monotonic() < deadline: time.sleep(5)
        timed_out = child.poll() is None and not stopping
        if timed_out:
            print('PHASE_LIMIT', case, flush=True)
            child.send_signal(signal.SIGTERM)
        try: code = child.wait(timeout=7200)
        except subprocess.TimeoutExpired:
            child.kill(); child.wait(); raise RuntimeError('Worker did not stop after signal: '+case)
    print('END', case, code, 'timed_out', timed_out, flush=True)
    if stopping: break
    if timed_out:
        assert code in (0, 130, -15), (case, code)
    elif code != 0: raise RuntimeError('Worker failed: '+case+' exit '+str(code))
if stopping: raise SystemExit(130)
print('SEQUENTIAL_PHASES_FINISHED', flush=True)
