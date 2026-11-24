import hashlib,json,pathlib,shutil,subprocess,tarfile
suite=pathlib.Path('/workspace/higen-sbm-suite-20261108')
assert (suite/'smoke-v2.log').read_text().rstrip().endswith('ALL_SUITE_SMOKE_CHECKS_COMPLETE')
verified=json.loads((suite/'exp/suite-smoke-v2/online-verification.json').read_text())
assert {row['phase'] for row in verified}=={'R1','R3','R5','R9','R10'}
archive=pathlib.Path('/tmp/sbm-suite-code-v3.tar.gz')
assert hashlib.sha256(archive.read_bytes()).hexdigest()=='9ea00fc99c6e18bec086365c479a4fd730cfbe484ebd2e1f3d9cdf10ba9c2725'
versions=suite/'source_versions'
shutil.copy2(suite/'source_bundle.tar.gz',versions/'v2.tar.gz')
shutil.copy2(suite/'source_manifest.json',versions/'v2.json')
with tarfile.open(archive) as source: source.extractall(suite)
manifest=json.loads(pathlib.Path('/tmp/sbm-suite-source-manifest-v3.json').read_text())
for name,expected in manifest['files'].items():
    assert hashlib.sha256((suite/name.replace(chr(92),'/')).read_bytes()).hexdigest()==expected,name
shutil.copy2(archive,suite/'source_bundle.tar.gz')
shutil.copy2('/tmp/sbm-suite-source-manifest-v3.json',suite/'source_manifest.json')
shutil.copy2('/workspace/higen-sbm-repro-next/utils/orca/orca',suite/'utils/orca/orca')
runtime=json.loads((suite/'runtime_environment.json').read_text())
runtime['source_archive_sha256']=manifest['archive_sha256']
(suite/'runtime_environment.json').write_text(json.dumps(runtime,indent=2)+'\n')
python=str(suite/'.venv/bin/python')
subprocess.run([python,'-m','unittest','discover','-s','tests','-p','test_sbm_suite.py','-v'],cwd=suite,check=True)
subprocess.run([python,'-u','run_sbm_suite.py','prepare','--data-root','data/scaling-v1','--output','exp/selected-suite','--base-epochs','1500'],cwd=suite,check=True)
conf=pathlib.Path('/etc/supervisor/conf.d/higen-sbm-selected-suite-20261108.conf')
assert not conf.exists()
conf.write_text(f'''[program:higen-sbm-selected-suite-20261108]
directory={suite}
command={suite}/.venv/bin/python -u run_sbm_suite.py launch --plan exp/selected-suite/plan.json
environment=OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",NUMEXPR_NUM_THREADS="2",WANDB_MODE="online",WANDB_ENTITY="zhuraa-usi-universit-della-svizzera-italiana",WANDB_PROJECT="higen-reproducibility",PYTHONPATH="{suite}/sdk"
autostart=false
autorestart=false
startsecs=5
stopasgroup=true
killasgroup=true
stdout_logfile={suite}/selected-suite.log
stderr_logfile={suite}/selected-suite-error.log
''')
for command in (['supervisorctl','reread'],['supervisorctl','update','higen-sbm-selected-suite-20261108'],['supervisorctl','start','higen-sbm-selected-suite-20261108']): subprocess.run(command,check=True)
