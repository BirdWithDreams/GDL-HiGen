"""Reusable version of the pre-dispatch IMDB integration gate."""
import json
from pathlib import Path
import pickle


if __name__=='__main__':
    root=Path('reports/imdb-binary');e=json.loads((root/'integration-evaluation.json').read_text())
    with Path('exp/imdb_integration/imdb6_integration/-integration/train_stats.p').open('rb') as f:stats=pickle.load(f)
    assert e['valid_count']==3 and e['split']=='dev' and stats['optimizer_steps']==2
    (root/'integration-gate.json').write_text(json.dumps({'passed':True,'valid_generated':3,'optimizer_steps':2,
                                                        'losses':[float(x) for x in stats['train_loss']],
                                                        'main_test_used':False},indent=2)+'\n')
    print('IMDB integration gate passed')
