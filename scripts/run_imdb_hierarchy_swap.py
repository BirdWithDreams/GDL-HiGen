"""Run only prevalidated C/D IMDB hybrid models, sequentially on CPU."""
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

import numpy as np
import yaml

OUT=Path('reports/imdb-hierarchy-swap')
ENV=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MPLBACKEND='Agg',MPLCONFIGDIR='/tmp/higen-matplotlib')


def run(argv,log,records,timeout=300):
    started=time.perf_counter();code=None;error=None
    try:
        with (OUT/log).open('w') as f:code=subprocess.run(argv,env=ENV,stdout=f,stderr=subprocess.STDOUT,timeout=timeout).returncode
    except subprocess.TimeoutExpired:error=f'timed out after {timeout}s'
    record={'argv':argv,'log':log,'seconds':time.perf_counter()-started,'returncode':code,'error':error}
    records.append(record);(OUT/'commands.json').write_text(json.dumps(records,indent=2)+'\n')
    if code!=0 or error:raise RuntimeError(record)
    print(log,round(record['seconds'],2),'seconds',flush=True)


def main():
    old=json.loads(Path('data/imdb/cache/imdb_binary120/156e72e4b6362d89/manifest.json').read_text())
    old_config=yaml.safe_load(Path('configs/imdb_binary/higen_imdb_seed51101.yaml').read_text())
    configs=[]
    for variant in 'CD':
        audit=json.loads((OUT/variant/'dataset-audit.json').read_text())
        assert audit['graphs_verified']==120 and audit['all_preserved_and_consistent']
        manifest=json.loads((Path(audit['cache_path'])/'manifest.json').read_text())
        assert old['source_ids']==manifest['source_ids'] and old['splits']==manifest['splits']
        assert manifest['resolved_max_num_nodes_all']==55
        for seed in (51101,52202,53303):
            path=Path(f'configs/imdb_hierarchy_sensitivity/higen_imdb_swap_{variant}_seed{seed}.yaml')
            config=yaml.safe_load(path.read_text())
            assert config['model']==old_config['model'] and config['train']==old_config['train']
            assert config['test']['num_test_gen']==60 and config['dataset']['node_order']=='BFSDC'
            run_dir=Path(config['exp_dir'])/'imdb_binary120'/f'-seed{seed}'
            if run_dir.exists():raise RuntimeError(f'Refusing to overwrite {run_dir}')
            configs.append((variant,seed,path,run_dir))
    records=[]
    for variant,seed,path,run_dir in configs:
        run([sys.executable,'-u','-B','main.py','-c',str(path),'--gpu','-1','--tag',f'seed{seed}'],
            f'{variant}-seed{seed}-train.log',records)
        with (run_dir/'train_stats.p').open('rb') as f:stats=pickle.load(f)
        assert stats['optimizer_steps']==1260 and len(stats['train_loss'])==1260
        assert np.isfinite(stats['train_loss']).all()
        run([sys.executable,'-u','-B','main.py','-c',str(run_dir/'config.yaml'),'--gpu','-1',
             '--test','--model_name','30','--tag','generation60'],
            f'{variant}-seed{seed}-generate.log',records)
        generated=run_dir/'-generation60/gen_graphs_epoch_0000030.pickle.xz'
        run([sys.executable,'-B','-m','scripts.evaluate_ws','--config',str(path),'--generated',str(generated)],
            f'{variant}-seed{seed}-evaluation.json',records,timeout=90)

if __name__=='__main__':main()
