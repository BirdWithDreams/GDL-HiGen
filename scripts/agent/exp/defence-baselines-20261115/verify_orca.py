import json,hashlib,pickle
from pathlib import Path
import networkx as nx
import numpy as np
from utils.eval_helper import orca,simple_graph
from utils.sbm_monitor import graphs_from_files
from unittest.mock import patch
from types import SimpleNamespace
p=nx.path_graph(3);loops=p.copy();loops.add_edge(1,1)
a=orca(p);b=orca(loops);assert a.shape==(3,15) and np.array_equal(a,b);assert loops.has_edge(1,1)
assert np.array_equal(a[:,0],[1,2,1])
assert not orca(nx.empty_graph(3)).any()
with patch('utils.eval_helper.sp.run',return_value=SimpleNamespace(returncode=0,stdout='',stderr='rejected')):
 try:orca(p)
 except RuntimeError as e:assert 'rejected' in str(e)
 else:raise AssertionError('Missing explicit ORCA failure')
report={}
for case in ['Ego2','DD2']:
 files=sorted((Path.cwd().parent/'data'/case/'model_higen_dev_BFSDC_precompute').glob('*.p'))
 graphs=graphs_from_files(files);loops=sum(nx.number_of_selfloops(g) for g in graphs);affected=sum(nx.number_of_selfloops(g)>0 for g in graphs)
 for g in graphs:
  result=orca(g);assert result.shape==(len(g),15) and np.isfinite(result).all()
 report[case]={'validation_graphs':len(graphs),'graphs_with_selfloops':affected,'selfloops_removed_for_metrics':loops,'all_orca_passed':True}
 print('ORCA_VERIFIED',case,report[case],flush=True)
(Path.cwd().parent/'orca_verification.json').write_text(json.dumps(report,indent=2))
