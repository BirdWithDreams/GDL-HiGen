import hashlib,json,pathlib,subprocess
base=pathlib.Path('/workspace/higen-sbm-biased-checks-20261108')
source=base/'benchmark_sbm_concurrency.py'
assert hashlib.sha256(source.read_bytes()).hexdigest()=='9ce05c7badd8082eac9b31ef599a8c5ea9d8bd53bfe93215be6d3c34979b8de3'
conf=pathlib.Path('/etc/supervisor/conf.d/higen-sbm-concurrency-20261108.conf')
assert not conf.exists()
protocol={'kind':'bounded throughput and resource diagnostic','paper_sections':'HiGen section 5 and Appendices C.1/D read and mapped in PAPER_CONFIGURATION_AUDIT.md','output':'exp/concurrency-20261108','epochs_per_worker':2,'workers_per_case':[2,3],'batch_size':2,'mask':'BiasedTransformer with known parent-neighbor community mask','train_validation_test':[128,32,40],'seed':1234,'widths':[64,128],'weight_decay':[0,0.0001],'optimizer':'Adam','learning_rate':0.0005,'amp':False,'numerical_library_threads':2,'preserve_existing_checkpoints':True,'evaluation':'Triple case evaluates train/validation objectives and 32 generated graphs, one sampling seed; timing only, test not scored.'}
(base/'exp/concurrency-protocol-20261108.json').write_text(json.dumps(protocol,indent=2)+'\n')
conf.write_text(f'''[program:higen-sbm-concurrency-20261108]
directory={base}
command={base}/.venv/bin/python -u benchmark_sbm_concurrency.py coordinator --output exp/concurrency-20261108
environment=OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",NUMEXPR_NUM_THREADS="2",WANDB_MODE="disabled"
autostart=false
autorestart=false
startsecs=5
stopasgroup=true
killasgroup=true
stdout_logfile={base}/exp/concurrency-20261108.log
stderr_logfile={base}/exp/concurrency-20261108-error.log
''')
for command in (['supervisorctl','reread'], ['supervisorctl','update','higen-sbm-concurrency-20261108'], ['supervisorctl','start','higen-sbm-concurrency-20261108']):
    subprocess.run(command,check=True)
