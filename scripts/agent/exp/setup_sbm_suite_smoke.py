import hashlib,json,pathlib,shutil,subprocess,tarfile
suite=pathlib.Path('/workspace/higen-sbm-suite-20261108')
base=pathlib.Path('/workspace/higen-sbm-repro-next')
archive=pathlib.Path('/tmp/sbm-suite-code-v1.tar.gz')
assert (suite/'PREPARATION_ROOT').exists()
assert (suite/'data/scaling-v1/manifest.json').exists()
assert hashlib.sha256(archive.read_bytes()).hexdigest()=='bdb190fea9b31e9e5c05471ba89ad74097843c81e7c96a071d1abf14c10d8d7b'
assert not (suite/'run_sbm_suite.py').exists()
with tarfile.open(archive) as source: source.extractall(suite)
manifest=json.loads(pathlib.Path('/tmp/sbm-suite-source-manifest-v1.json').read_text())
for name,expected in manifest['files'].items():
    assert hashlib.sha256((suite/name.replace(chr(92),'/')).read_bytes()).hexdigest()==expected,name
shutil.copy2(archive,suite/'source_bundle.tar.gz')
shutil.copy2('/tmp/sbm-suite-source-manifest-v1.json',suite/'source_manifest.json')
for name in ('.venv','sdk'):
    (suite/name).symlink_to(base/name,target_is_directory=True)
shutil.copy2(base/'utils/orca/orca',suite/'utils/orca/orca')
(suite/'exp').mkdir()
(suite/'run_smoke_checks.py').write_text('''import subprocess,sys
commands=[
 [sys.executable,'-m','unittest','discover','-s','tests','-p','test_bipart_attention.py','-v'],
 [sys.executable,'-m','unittest','discover','-s','tests','-p','test_sbm_suite.py','-v'],
 [sys.executable,'-u','run_sbm_suite.py','prepare','--data-root','data/scaling-v1','--output','exp/suite-smoke','--smoke','--base-epochs','1500'],
 [sys.executable,'-u','run_sbm_suite.py','launch','--plan','exp/suite-smoke/plan.json']]
for command in commands: subprocess.run(command,check=True)
print('ALL_SUITE_SMOKE_CHECKS_COMPLETE',flush=True)
''')
conf=pathlib.Path('/etc/supervisor/conf.d/higen-sbm-suite-smoke-20261108.conf')
assert not conf.exists()
conf.write_text(f'''[program:higen-sbm-suite-smoke-20261108]
directory={suite}
command={suite}/.venv/bin/python -u run_smoke_checks.py
environment=OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",NUMEXPR_NUM_THREADS="2",WANDB_MODE="online",WANDB_ENTITY="zhuraa-usi-universit-della-svizzera-italiana",WANDB_PROJECT="higen-reproducibility",PYTHONPATH="{suite}/sdk"
autostart=false
autorestart=false
startsecs=5
stopasgroup=true
killasgroup=true
stdout_logfile={suite}/smoke.log
stderr_logfile={suite}/smoke-error.log
''')
for command in (['supervisorctl','reread'],['supervisorctl','update','higen-sbm-suite-smoke-20261108'],['supervisorctl','start','higen-sbm-suite-smoke-20261108']): subprocess.run(command,check=True)
