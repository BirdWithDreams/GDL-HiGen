"""Deterministic representative BA replay; all metrics independently recomputed in analysis."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


if __name__=='__main__':
    root=Path('reports/ba-multiseed-2026-11-13')
    run=json.loads((root/'protocol.json').read_text())['runs'][0]
    directory=Path(run['run_dir'])
    argv=[sys.executable,'-u','-B','main.py','-c',str(directory/'config.yaml'),'--gpu','-1','--test','--model_name','30','--tag','replay60']
    tick=time.perf_counter()
    with (root/'representative-replay.log').open('w') as stream:
        subprocess.run(argv,check=True,stdout=stream,stderr=subprocess.STDOUT,timeout=90,
                       env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MPLBACKEND='Agg',MPLCONFIGDIR='/tmp/higen-matplotlib'))
    sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    original=directory/'-generation60/gen_graphs_epoch_0000030.pickle.xz'
    replay=directory/'-replay60/gen_graphs_epoch_0000030.pickle.xz'
    assert sha(original)==sha(replay)
    (root/'replay.json').write_text(json.dumps({'training_seed':run['training_seed'],'sampling_seed':run['sampling_seed'],
                                              'argv':argv,'seconds':time.perf_counter()-tick,'byte_identical':True,
                                              'weighted_sha256':sha(original)},indent=2)+'\n')
    print('Representative 60-graph replay is byte-identical')
