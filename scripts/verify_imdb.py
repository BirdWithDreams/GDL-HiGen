"""Representative fixed-seed replay without retraining or modifying original outputs."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


if __name__=='__main__':
    root=Path('reports/imdb-binary');run=json.loads((root/'protocol.json').read_text())['runs'][0]
    directory=Path(run['run_dir']);argv=[sys.executable,'-u','-B','main.py','-c',str(directory/'config.yaml'),
                                        '--gpu','-1','--test','--model_name','30','--tag','replay60']
    tick=time.perf_counter()
    with (root/'replay.log').open('w') as f:
        subprocess.run(argv,check=True,stdout=f,stderr=subprocess.STDOUT,timeout=120,
                       env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MPLBACKEND='Agg',MPLCONFIGDIR='/tmp/higen-matplotlib'))
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    original=directory/'-generation60/gen_graphs_epoch_0000030.pickle.xz';other=directory/'-replay60/gen_graphs_epoch_0000030.pickle.xz'
    assert sha(original)==sha(other)
    (root/'replay.json').write_text(json.dumps({'byte_identical':True,'weighted_sha256':sha(original),'argv':argv,
                                              'seconds':time.perf_counter()-tick},indent=2)+'\n')
    print('Representative 60-output replay is byte-identical')
