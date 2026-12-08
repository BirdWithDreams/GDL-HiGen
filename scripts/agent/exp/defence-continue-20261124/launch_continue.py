"""Defence continuation, 2026-11-24 (one Slurm job, one 2g MIG slice).

Workers, started together:
  Ego2/control  resume run_study.py from results/Ego2/control/latest.json (step 34,300, W&B 8d6f83e0)
  DD2/control   resume run_study.py from results/DD2/control/latest.json (step 37,298, W&B 420e62d6)
  enzyme-test   enzyme_test_eval.py: test-set scores of the finished Enzyme runs from saved samples (CPU)
Training code, data and settings are those of defence-baselines-20261115 (unchanged except that
memory_monitor.py now also accepts a 48GB slice). A worker failure does not stop the others; the job
exits non-zero if any worker failed. SIGTERM (time limit, scancel, preemption) is forwarded; run_study
saves its full state and exits 130, so the job can simply be resubmitted.
"""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

STAGE = Path(__file__).resolve().parent
SOURCE = Path('/home/zhuraa/projects/GDL-HiGen/exp/defence-baselines-20261115/source')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    for name, expected in json.loads((SOURCE / 'deployment_manifest.json').read_text())['files'].items():
        assert sha(SOURCE / name) == expected, name
    for name, expected in json.loads((STAGE / 'stage_manifest.json').read_text()).items():
        assert sha(STAGE / name) == expected, name
    assert len(os.environ['CUDA_VISIBLE_DEVICES'].split(',')) == 1
    print('SOURCE_VERIFIED', flush=True)
    subprocess.run([sys.executable, '-u', 'verify_orca.py'], cwd=SOURCE, check=True)
    children, handles = {}, []
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True
        for child in children.values():
            if child.poll() is None:
                child.send_signal(signal.SIGTERM)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        for case in ('Ego2', 'DD2'):
            folder = SOURCE / 'results' / case / 'control'
            if (folder / 'complete.json').exists():
                print('ALREADY_COMPLETE', case, flush=True)
                continue
            latest = json.loads((folder / 'latest.json').read_text())
            assert Path(latest['checkpoint']).is_file(), latest
            print('START', case, latest['optimizer_step'], latest['run_id'], flush=True)
            handle = (SOURCE / 'results' / case / 'control.log').open('a')
            handles.append(handle)
            children[case] = subprocess.Popen([sys.executable, '-u', 'run_study.py', '--case', case, '--arm', 'control'],
                                              cwd=SOURCE, stdout=handle, stderr=subprocess.STDOUT)
        output = STAGE / 'results' / 'enzyme-test'
        if not (output / 'enzyme-penalty.json').exists():
            output.mkdir(parents=True, exist_ok=True)
            handle = (STAGE / 'results' / 'enzyme-test.log').open('a')
            handles.append(handle)
            env = {**os.environ, 'CUDA_VISIBLE_DEVICES': ''}
            children['enzyme-test'] = subprocess.Popen(
                [sys.executable, '-u', str(STAGE / 'enzyme_test_eval.py'), '--output', str(output), '--workers', '6',
                 '--wandb'], cwd=STAGE, stdout=handle, stderr=subprocess.STDOUT, env=env)
            print('START enzyme-test', flush=True)
        reported = set()
        while any(c.poll() is None for c in children.values()):
            for name, child in children.items():
                if child.poll() is not None and name not in reported:
                    reported.add(name)
                    print('END', name, child.returncode, flush=True)
            time.sleep(5)
    finally:
        stop()
        for child in children.values():
            try:
                child.wait(timeout=1500)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        for handle in handles:
            handle.close()
    codes = {name: child.returncode for name, child in children.items()}
    print('CODES', codes, flush=True)
    if stopping:
        raise SystemExit(130)
    if any(code != 0 for code in codes.values()):
        raise SystemExit(1)
    print('DEFENCE_CONTINUATION_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
