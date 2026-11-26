"""Bounded real-model smoke checks; never launches the 1,000-epoch study."""
import copy
import json
from pathlib import Path
import shutil
import time
import torch
import numpy as np
from scripts import extended_training as ex


def equal(a,b):
    if isinstance(a,torch.nn.parameter.UninitializedParameter):return isinstance(b,type(a))
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.dtype==b.dtype and a.shape==b.shape and (
            torch.equal(a,b) or (a.is_floating_point() and torch.allclose(a,b,rtol=0,atol=0,equal_nan=True)))
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b,equal_nan=True)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


def state(path):return ex.trusted_load(path/'checkpoints/latest.pt')


def compare(a,b):
    fields=('model','optimizer','scheduler','rng','optimizer_step','epoch')
    for field in fields:assert equal(a[field],b[field]),field
    assert [r['train_loss'] for r in a['history']]==[r['train_loss'] for r in b['history']]


def main():
    torch.set_num_threads(1)
    root=ex.OUT/'smoke-release'
    if root.exists():raise RuntimeError('Preserving existing smoke evidence; choose a fresh smoke directory before rerun')
    root.mkdir(parents=True);started=time.perf_counter();results={}
    # Four optimizer updates, two complete epochs, on archived data; no dataset regeneration.
    base=root/'uninterrupted'
    ex.train_run('ws0',1101,output=base,stop_epoch=2,validation_interval=0,max_batches=2)
    enabled=root/'validation-enabled'
    ex.train_run('ws0',1101,output=enabled,stop_epoch=2,validation_interval=1,max_batches=2)
    compare(state(base),state(enabled));results['validation_does_not_change_train_state_ws0']=True
    # A fresh process-equivalent construction reloads state after a simulated failure mid epoch2.
    interrupted=root/'interrupted'
    try:
        ex.train_run('ws0',1101,output=interrupted,stop_epoch=2,validation_interval=0,
                     max_batches=2,interrupt_batch=(2,1))
        raise AssertionError('Expected interruption not observed')
    except RuntimeError as error:
        assert 'SMOKE simulated' in str(error)
    assert state(interrupted)['epoch']==1 and state(interrupted)['optimizer_step']==2
    ex.train_run('ws0',1101,output=interrupted,resume=True,stop_epoch=2,
                 validation_interval=0,max_batches=2)
    compare(state(base),state(interrupted));results['abrupt_mid_epoch_resume_matches_uninterrupted_exactly']=True
    graceful=root/'graceful'
    outcome=ex.train_run('ws0',1101,output=graceful,stop_epoch=2,validation_interval=0,
                        max_batches=2,signal_batch=(1,1))
    assert outcome=='interrupted' and state(graceful)['epoch']==1
    ex.train_run('ws0',1101,output=graceful,resume=True,stop_epoch=2,validation_interval=0,max_batches=2)
    compare(state(base),state(graceful));results['real_SIGINT_epoch_boundary_resume_exact']=True
    # Both IMDB representations must support meaningful dev-loss forwards with isolation.
    for condition in ('imdb-a','imdb-b'):
        path=root/condition
        ex.train_run(condition,51101,output=path,stop_epoch=1,validation_interval=1,max_batches=2)
        assert state(path)['history'][0]['validation_loss'] is not None
        results[condition+'_validation_finite']=True
        isolated=root/(condition+'-no-validation')
        ex.train_run(condition,51101,output=isolated,stop_epoch=1,validation_interval=0,max_batches=2)
        compare(state(path),state(isolated));results[condition+'_validation_isolated_exact']=True
        # Existing generation implementation accepts the new wrapped model state.
        ex.evaluate(condition,51101,[1],output=path,count=3,smoke=True)
        report=json.loads((path/'evaluation/epoch_0001/metrics.json').read_text())
        assert report['generated_count']==3 and len(report['validity'])==3
        results[condition+'_generation_evaluation']=dict(outputs=3,valid=report['valid_count'])
    ex.evaluate('ws0',1101,[2],output=base,count=3,smoke=True)
    report=json.loads((base/'evaluation/epoch_0002/metrics.json').read_text())
    assert report['generated_count']==3
    results['ws0_generation_evaluation']=dict(outputs=3,valid=report['valid_count'])
    ex.check_historical()
    results['smoke_optimizer_updates']=25
    results['note']='25 optimizer updates include one discarded partial-epoch update; all smoke datasets use only two batches per epoch.'
    results['seconds']=time.perf_counter()-started
    ex.atomic_json(ex.OUT/'smoke-results.json',results)
    print(json.dumps(results,indent=2))

if __name__=='__main__':main()
