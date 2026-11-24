import hashlib
import pathlib
import shutil
import subprocess
import sys
import tarfile

archive = pathlib.Path('/tmp/sbm-mask-code-20261108.tar.gz')
assert hashlib.sha256(archive.read_bytes()).hexdigest() == sys.argv[1]
base = pathlib.Path('/workspace/higen-sbm-repro-next')
stage = pathlib.Path('/workspace/higen-sbm-mask-20261108')
stage.mkdir(exist_ok=True)
with tarfile.open(archive) as source:
    source.extractall(stage)
for name in ('.venv', 'data', 'sdk'):
    if not (stage/name).exists():
        (stage/name).symlink_to(base/name, target_is_directory=True)
    assert (stage/name).resolve() == (base/name).resolve()
shutil.copy2(base/'utils/orca/orca', stage/'utils/orca/orca')
(stage/'exp').mkdir(exist_ok=True)
for name in ('sbm-higen-fresh-20261106', 'sbm-higen-fresh-20261106-error.log'):
    (stage/'exp'/name).symlink_to(base/'exp'/name, target_is_directory=name.endswith('20261106'))
(stage/'run_checks.py').write_text('''import subprocess,sys
commands = [
    [sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_bipart_attention.py', '-v'],
    [sys.executable, '-u', 'smoke_sbm_attention.py', '--output', 'exp/mask-smoke'],
    [sys.executable, '-u', 'benchmark_sbm_evaluation.py', '--output', 'exp/masked-evaluation-timing', '--attention-mask'],
]
for command in commands:
    subprocess.run(command, check=True)
print('MASK_CHECKS_COMPLETE', flush=True)
''')
conf = pathlib.Path('/etc/supervisor/conf.d/higen-sbm-mask-checks.conf')
assert not conf.exists()
conf.write_text(f'''[program:higen-sbm-mask-checks]
directory={stage}
command={stage}/.venv/bin/python -u run_checks.py
environment=OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",NUMEXPR_NUM_THREADS="2",WANDB_MODE="disabled"
autostart=false
autorestart=false
startsecs=5
stopasgroup=true
killasgroup=true
stdout_logfile={stage}/exp/checks.log
stderr_logfile={stage}/exp/checks-error.log
''')
subprocess.run(['supervisorctl', 'reread'], check=True)
subprocess.run(['supervisorctl', 'update', 'higen-sbm-mask-checks'], check=True)
subprocess.run(['supervisorctl', 'start', 'higen-sbm-mask-checks'], check=True)

