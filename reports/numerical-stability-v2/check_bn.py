"""Bounded fixed-checkpoint validation comparison; no optimization/generation."""
from pathlib import Path
import sys
import json
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from scripts import protocol_training as t
from scripts.protocol_stable import resolve
from scripts.protocol_numerics import numerical_protocol
from scripts.protocol_bn_calibration import calibrated_copy
sys.path.insert(0,str(ROOT/'reports/validation-spike-diagnostic'))
import diagnose as d


def main():
    torch.set_num_threads(1);out=Path(__file__).resolve().parent/'bn-comparison'
    if out.exists():raise FileExistsError(out)
    out.mkdir();run=ROOT/'exp/protocol-engineering/ws0-width64-stable-v2-smoke100'
    guards={str(p):t.digest(p) for p in run.rglob('*') if p.is_file()}
    c=resolve('configs/protocol/width64_ws0_stable_v2.yaml');train,dev=t.datasets(c)
    rows=[]
    with numerical_protocol():
        model,_=t.construct_model(c,True)
        for step in [25,50,75,100]:
            state=t.trusted_load(run/f'checkpoints/step_{step:08d}.pt');model.load_state_dict(state['model'])
            before=d.fingerprint(model.state_dict());rng=d.fingerprint(t.rng_state(train))
            ordinary=t.validate_loss(model,dev,2,9000001)
            calibrated,meta=calibrated_copy(model,train,2)
            value=t.validate_loss(calibrated,dev,2,9000001)
            again=t.validate_loss(calibrated,dev,2,9000001)
            assert value==again
            assert before==d.fingerprint(model.state_dict()) and rng==d.fingerprint(t.rng_state(train))
            row=dict(step=step,ordinary_eval=ordinary,training_only_calibrated_eval=value,metadata=meta)
            rows.append(row);print(row['step'],ordinary,value,flush=True)
    assert all(t.digest(Path(p))==h for p,h in guards.items())
    t.atomic_json(out/'summary.json',rows)
    t.atomic_json(out/'verification.json',dict(original_model_unchanged=True,checkpoints_unchanged=True,rng_restored=True,exact_repeat=True,forward_count=4*(6+42+6+6),optimizer_updates=0))


if __name__=='__main__':main()
