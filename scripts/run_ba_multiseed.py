"""Gated BA preparation and three sequential fixed-budget CPU models."""
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

import numpy as np
import yaml


ROOT=Path('reports/ba-multiseed-2026-11-13')
ENV=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MPLBACKEND='Agg',MPLCONFIGDIR='/tmp/higen-matplotlib')


def command(argv,name,records,timeout=300):
    tick=time.perf_counter(); code=None; error=None
    try:
        with (ROOT/name).open('w') as stream:
            code=subprocess.run(argv,stdout=stream,stderr=subprocess.STDOUT,timeout=timeout,env=ENV).returncode
    except subprocess.TimeoutExpired:
        error=f'Timeout after {timeout}s'
    records.append({'argv':argv,'log':name,'seconds':time.perf_counter()-tick,'returncode':code,'error':error})
    (ROOT/'commands.json').write_text(json.dumps(records,indent=2)+'\n')
    if code!=0 or error: raise RuntimeError(f'{name} failed; recorded without replacing/excluding the run')
    print(name,'passed',round(records[-1]['seconds'],2),'seconds',flush=True)


if __name__=='__main__':
    gate=json.loads((ROOT/'integration-gate.json').read_text())
    assert gate['passed']
    protocol=json.loads((ROOT/'protocol.json').read_text())
    baseline=yaml.safe_load(Path('configs/ws_multiseed/higen_ws_p010_seed11101.yaml').read_text())
    for run in protocol['runs']:
        c=yaml.safe_load(Path(run['config']).read_text())
        assert c['model']==baseline['model'] and c['train']==baseline['train']
        assert c['dataset']['node_order']==baseline['dataset']['node_order']
        assert c['dataset']['coarsening_alg']=='SC0' and c['test']['num_test_gen']==60
        if Path(run['run_dir']).exists(): raise RuntimeError('Refusing to overwrite existing experiment')
    records=[]
    command([sys.executable,'-u','-B','-m','scripts.prepare_ba','--config',protocol['runs'][0]['config'],
             '--report-dir',str(ROOT)],'preprocessing.log',records)
    audit=json.loads((ROOT/'dataset-audit.json').read_text())
    assert audit['graphs_verified']==120 and audit['split_counts']=={'train':84,'dev':12,'test':24}
    for run in protocol['runs']:
        name=f'seed{run["training_seed"]}'; path=Path(run['run_dir'])
        command([sys.executable,'-u','-B','main.py','-c',run['config'],'--gpu','-1','--tag',name],name+'-train.log',records)
        with (path/'train_stats.p').open('rb') as stream: stats=pickle.load(stream)
        assert stats['optimizer_steps']==1260 and len(stats['train_loss'])==1260 and np.isfinite(stats['train_loss']).all()
        command([sys.executable,'-u','-B','main.py','-c',str(path/'config.yaml'),'--gpu','-1','--test',
                 '--model_name','30','--tag','generation60'],name+'-generate.log',records)
    for run in protocol['runs']:
        name=f'seed{run["training_seed"]}'
        command([sys.executable,'-B','-m','scripts.evaluate_ws','--config',run['config'],'--generated',
                 str(Path(run['run_dir'])/'-generation60/gen_graphs_epoch_0000030.pickle.xz'),
                 '--hub-diagnostics'],name+'-evaluation.json',records,timeout=60)
