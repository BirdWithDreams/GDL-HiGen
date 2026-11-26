"""Reproduce the integration gate before dispatching full BA models."""
import json
from pathlib import Path
import pickle


if __name__=='__main__':
    root=Path('reports/ba-multiseed-2026-11-13')
    evaluation=json.loads((root/'integration-evaluation.json').read_text())
    with Path('exp/ba_integration/ba6_n30_m2_integration/-integration/train_stats.p').open('rb') as stream:
        stats=pickle.load(stream)
    assert stats['optimizer_steps']==2 and evaluation['valid_count']==3
    assert evaluation['split']=='dev' and evaluation['reference_count']==1
    (root/'integration-gate.json').write_text(json.dumps({
        'passed':True,'optimizer_steps':2,'valid_generated':3,
        'losses':[float(x) for x in stats['train_loss']],
        'reference':'integration dev only; no main-cohort test metrics'},indent=2)+'\n')
    print('Integration gate passed')
