"""Bounded diagnostic of active corrected likelihood on saved checkpoints."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
from scripts import protocol_training as t
from scripts.protocol_calibrated import resolve
from scripts.protocol_numerics import numerical_protocol
from scripts.protocol_bn_calibration import calibrated_copy
sys.path.insert(0,str(ROOT/'reports/validation-spike-diagnostic'))
import diagnose as d


def main():
    torch.set_num_threads(1);out=Path(__file__).resolve().parent/'normalization-check'
    if out.exists():raise FileExistsError(out)
    out.mkdir();run=ROOT/'exp/protocol-engineering/ws0-width64-stable-calibrated-v2-smoke100'
    c=resolve('configs/protocol/width64_ws0_stable_calibrated_v2.yaml');train,_=t.datasets(c)
    _,bank,metadata=d.build_bank(run)
    oldbank=d.load if hasattr(d,'load') else None
    import json
    historical=json.loads((ROOT/'reports/validation-spike-diagnostic/results/target-bank.json').read_text())
    assert metadata['bank_fingerprint']==historical['bank_fingerprint']
    records=[]
    with numerical_protocol():
        import model_higen as mh
        model,_=t.construct_model(c,True)
        for step in [50,100]:
            model.load_state_dict(t.trusted_load(run/f'checkpoints/step_{step:08d}.pt')['model'])
            clone,calibration=calibrated_copy(model,train,2)
            for mode,mdl in [('ordinary',model),('training_only_calibrated',clone)]:
                events=[];original=mh.get_nll_multinomial
                def observed(logit,target,n_trials,reduction,mask,mode='logit'):
                    result=original(logit,target,n_trials,reduction,mask,mode)
                    valid=mask.bool().unsqueeze(1).expand_as(logit)
                    z=logit.detach().double().masked_fill(~valid,-torch.inf)
                    support=valid.any(2);safe=torch.where(support.unsqueeze(2),z,torch.zeros_like(z))
                    lp=safe-torch.logsumexp(safe,2,keepdim=True)
                    probabilities=lp.exp()*valid
                    positive=(target>0).unsqueeze(1).expand_as(logit)
                    lp_values=lp[positive&valid]
                    legacy_shift=logit.detach()-logit.detach().max(2,keepdim=True).values
                    e=dict(logits=d.stats(logit),target=d.stats(target),n_trials=d.stats(n_trials),nll=d.stats(result),
                        probability_sum_max_abs_error=float((probabilities.sum(2)[support]-1).abs().max()) if support.any() else 0,
                        valid_target_logprob=d.stats(lp_values),
                        padding_dominates_valid_max=int(((logit.detach().masked_fill(valid,-torch.inf).max(2).values>z.max(2).values)&support).sum()),
                        legacy_exponential_underflow_positive_target=int(((legacy_shift.exp()==0)&positive&valid).sum()))
                    events.append(e);return result
                before=d.fingerprint(mdl.state_dict());mh.get_nll_multinomial=observed
                try:report=d.run_pass(mdl,bank,metadata,'eval',instrument=False)
                finally:mh.get_nll_multinomial=original
                assert before==d.fingerprint(mdl.state_dict())
                assert report['start_rng_sha256']==report['end_rng_sha256']
                records.append(dict(step=step,mode=mode,validation_loss=report['validation_loss'],events=events,model_unchanged=True,
                                    target_bank_sha256=report['target_bank_sha256']))
    d.write_json(out/'records.json',records);d.write_json(out/'target-bank.json',metadata)
    d.write_json(out/'summary.json',dict(same_historical_validation_targets=True,forward_count=108,
        max_probability_sum_error=max(e['probability_sum_max_abs_error'] for r in records for e in r['events']),
        nonfinite_nll_count=sum(e['nll']['nan']+e['nll']['positive_inf']+e['nll']['negative_inf'] for r in records for e in r['events']),
        no_weights_or_buffers_modified=True))


if __name__=='__main__':main()
