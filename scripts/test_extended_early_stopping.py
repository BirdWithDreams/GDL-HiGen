"""Policy unit tests and six-update real-model interruption/checkpoint smoke."""
import copy
import json
import math
from pathlib import Path
from unittest.mock import patch
import torch

from scripts import extended_training as ex
from scripts.test_extended_training import equal,compare,state


def policy_tests():
    # Before minimum: despite 150+ stale epochs, no stop until 300.
    s=ex.ValidationStopper()
    assert s.observe(50,1)['meaningful_improvement']
    for epoch in (100,150,200,250):assert not s.observe(epoch,1)['stop']
    assert s.observe(300,1)['stop']
    # Improvement at 250 resets the clock: exact patience expires at400, not300/350.
    s=ex.ValidationStopper()
    for epoch,loss in ((50,1),(100,.99),(150,.98),(200,.97),(250,.96)):
        assert not s.observe(epoch,loss)['stop']
    assert not s.observe(300,.96)['stop']
    assert not s.observe(350,.96)['stop']
    assert s.observe(400,.96)['stop']
    # Exact boundary, just below it, raw-best versus meaningful-clock distinction.
    s=ex.ValidationStopper();s.observe(50,100)
    assert not s.observe(100,99.95)['meaningful_improvement']
    assert s.state['best_loss']==99.95 and s.state['last_meaningful_epoch']==50
    assert s.observe(150,99.85005)['meaningful_improvement'] # exactly0.1% of99.95
    assert s.state['last_meaningful_epoch']==150
    clone=ex.ValidationStopper(state=s.state)
    assert clone.state==s.state
    for epoch in (200,250):assert not clone.observe(epoch,99.85005)['stop']
    assert clone.observe(300,99.85005)['stop']
    for invalid in (float('nan'),float('inf'),-float('inf')):
        before=copy.deepcopy(clone.state)
        try:clone.observe(350,invalid)
        except FloatingPointError:pass
        else:raise AssertionError('Nonfinite validation must fail')
        assert clone.state==before
    zero=ex.ValidationStopper();zero.observe(50,0)
    assert not zero.observe(100,0)['meaningful_improvement']
    # No training-loss argument enters the policy.
    return {'minimum_300':True,'patience_150':True,'relative_threshold_0_1_percent':True,
            'subthreshold_best_saved_without_patience_reset':True,'nan_inf_explicit_failure':True}


def main():
    torch.set_num_threads(1)
    out=ex.OUT/'early-stopping-smoke-verified'
    if out.exists():raise RuntimeError('Preserve prior smoke directory; choose a new path for a repeat')
    out.mkdir(parents=True);results=policy_tests()
    tiny={'min_epoch':3,'patience_epochs':2,'relative_delta':.001}
    def fixed_val(model,dev,seed):
        # Deliberately scripted validation stream ONLY in this isolated controller test.
        # The number of optimizer steps determines which smoke epoch just completed.
        counter[0]+=1
        return (1.0 if counter[0]==1 else .9995),6
    a=out/'uninterrupted';b=out/'resumed';counter=[0]
    with patch.object(ex,'COMPARE',(1,2,3,4)),patch.object(ex,'validation',side_effect=fixed_val):
        result=ex.train_run('ws0',1101,output=a,stop_epoch=4,validation_interval=1,
                            early_policy=tiny,max_batches=1)
        assert result=='early_stopped'
        final=state(a);assert final['epoch']==3 and final['optimizer_step']==3
        assert final['early_stopping_state']['best_epoch']==2
        assert final['early_stopping_state']['last_meaningful_epoch']==1
        assert (a/'checkpoints/final.pt').exists()
        best=ex.trusted_load(a/'checkpoints/best-validation.pt');assert best['epoch']==2
        before={p.name:ex.digest(p) for p in (a/'checkpoints').glob('epoch_*.pt')}
        assert {'epoch_0001.pt','epoch_0002.pt','epoch_0003.pt'}<=set(before)
        # A terminal checkpoint must not accidentally restart patience/training on --resume.
        assert ex.train_run('ws0',1101,output=a,resume=True,stop_epoch=4,
            validation_interval=1,early_policy=tiny,max_batches=1)=='already_finished'
        assert all(ex.digest(a/'checkpoints'/name)==h for name,h in before.items())
        counter[0]=0
        result=ex.train_run('ws0',1101,output=b,stop_epoch=4,validation_interval=1,
                           early_policy=tiny,max_batches=1,signal_batch=(2,1))
        assert result=='interrupted' and state(b)['epoch']==2
        assert state(b)['early_stopping_state']['last_meaningful_epoch']==1
        result=ex.train_run('ws0',1101,output=b,resume=True,stop_epoch=4,
                           validation_interval=1,early_policy=tiny,max_batches=1)
        assert result=='early_stopped'
        compare(state(a),state(b))
        assert state(a)['early_stopping_state']==state(b)['early_stopping_state']
        assert state(a)['termination']==state(b)['termination']
    selected,roles,missing=ex.discover_checkpoints(a)
    assert set(selected)=={2,3} and 'best-validation' in roles[2] and 'final' in roles[3]
    all_selected,_,_=ex.discover_checkpoints(a,all_checkpoints=True)
    assert set(all_selected)=={1,2,3}
    chosen,_,missing=ex.discover_checkpoints(a,[1,600,800,1000])
    assert set(chosen)=={1} and missing==[600,800,1000]
    results.update({'real_model_updates':6,'scripted_validation_for_controller_test_only':True,
        'complete_checkpoint_state_and_best_state_preserved':True,
        'designated_checkpoints_preserved':True,'terminal_resume_is_noop':True,
        'resume_matches_uninterrupted_model_optimizer_scheduler_rng_and_losses':True,
        'available_checkpoint_discovery':True})
    ex.check_historical()
    ex.atomic_json(ex.OUT/'early-stopping-tests.json',results)
    print(json.dumps(results,indent=2))

if __name__=='__main__':main()
