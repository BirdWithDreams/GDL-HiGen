"""Matched three-seed SC0-offset 7001 CPU runs; archived offset 2718 reused."""
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

import numpy as np
import yaml

OUT=Path('reports/imdb-hierarchy-sensitivity')
ENV=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MPLBACKEND='Agg',
         MPLCONFIGDIR='/tmp/higen-matplotlib')


def run(args,name,records,timeout=300):
    start=time.perf_counter();error=None;code=None
    try:
        with (OUT/name).open('w') as stream:
            code=subprocess.run(args,stdout=stream,stderr=subprocess.STDOUT,
                                env=ENV,timeout=timeout).returncode
    except subprocess.TimeoutExpired:
        error=f'timed out after {timeout} seconds'
    item={'argv':args,'log':name,'seconds':time.perf_counter()-start,
          'returncode':code,'error':error}
    records.append(item)
    (OUT/'commands.json').write_text(json.dumps(records,indent=2)+'\n')
    if code!=0 or error:raise RuntimeError(item)
    print(name,round(item['seconds'],2),'seconds',flush=True)


def main():
    phase=json.loads((OUT/'phase1.json').read_text())
    assert len(phase['graphs'])==12
    assert sum(any(not pair['weighted_coarse_isomorphic'] for pair in r['pairs'][:2])
               for r in phase['graphs'])>=1
    configs=[]
    for seed in (51101,52202,53303):
        base=yaml.safe_load(Path(f'configs/imdb_binary/higen_imdb_seed{seed}.yaml').read_text())
        path=Path(f'configs/imdb_hierarchy_sensitivity/higen_imdb_sc0_7001_seed{seed}.yaml')
        alt=yaml.safe_load(path.read_text())
        clone=json.loads(json.dumps(base));clone['exp_dir']=alt['exp_dir'];clone['dataset']['coarsening_seed']=7001
        assert clone==alt
        run_dir=Path(alt['exp_dir'])/alt['dataset']['name']/f'-seed{seed}'
        assert not run_dir.exists(),f'Existing run would be overwritten: {run_dir}'
        configs.append((seed,path,run_dir))
    records=[]
    run([sys.executable,'-u','-B','-m','scripts.prepare_imdb','--config',str(configs[0][1]),
         '--report-dir',str(OUT)],'preprocessing.log',records,timeout=300)
    audit=json.loads((OUT/'dataset-audit.json').read_text())
    assert audit['graphs_verified']==120 and audit['split_counts']=={'train':84,'dev':12,'test':24}
    base_manifest=json.loads(Path(phase['cache'],'manifest.json').read_text())
    variant_manifest=json.loads(Path(audit['cache_path'],'manifest.json').read_text())
    assert base_manifest['source_ids']==variant_manifest['source_ids']
    assert base_manifest['splits']==variant_manifest['splits']
    assert base_manifest['resolved_max_num_nodes_all']==variant_manifest['resolved_max_num_nodes_all']==55
    for seed,path,run_dir in configs:
        run([sys.executable,'-u','-B','main.py','-c',str(path),'--gpu','-1','--tag',f'seed{seed}'],
            f'seed{seed}-train.log',records)
        with (run_dir/'train_stats.p').open('rb') as stream:stats=pickle.load(stream)
        assert stats['optimizer_steps']==1260 and len(stats['train_loss'])==1260
        assert np.isfinite(stats['train_loss']).all()
        run([sys.executable,'-u','-B','main.py','-c',str(run_dir/'config.yaml'),
             '--gpu','-1','--test','--model_name','30','--tag','generation60'],
            f'seed{seed}-generate.log',records)
        generated=run_dir/'-generation60/gen_graphs_epoch_0000030.pickle.xz'
        run([sys.executable,'-B','-m','scripts.evaluate_ws','--config',str(path),
             '--generated',str(generated)],f'seed{seed}-evaluation.json',records,timeout=90)

if __name__=='__main__':main()
