"""Opt-in numerics v2. Legacy losses, decoder and architecture stay unchanged.

Single-process context required: aliases are restored on exit. Never use this
context concurrently with another model/protocol in the same process.
"""
from contextlib import contextmanager
import sys
import torch
import torch.nn.functional as F

VERSION = 'masked-logsumexp-v2'


def masked_multinomial(logit, target, n_trials, reduction, mask, mode='logit'):
    """Exact multinomial NLL on valid support; shape [targets, mixtures, bins].

    Empty support with zero trials has probability 1. Positive counts outside
    support (including valid -inf logits) have probability zero, hence +inf NLL.
    Malformed counts, valid NaN/+inf logits and nonbinary masks raise explicitly.
    Invalid padded values are ignored, including NaN/Inf. No input is mutated.
    """
    if logit.ndim!=3 or target.shape!=(logit.shape[0],logit.shape[2]) or mask.shape!=target.shape or n_trials.shape!=(logit.shape[0],):
        raise ValueError('Multinomial shape mismatch')
    if logit.shape[2]==0:raise ValueError('Use at least one padded column for empty-support rows')
    if reduction not in ('none','sum','mean'):raise ValueError('Unknown reduction')
    if mode not in ('logit','logitsigm'):raise ValueError('Unsupported multinomial mode')
    if not ((mask==0)|(mask==1)).all():raise ValueError('Nonbinary multinomial mask')
    if not torch.isfinite(target).all() or not torch.isfinite(n_trials).all() or (target<0).any() or (n_trials<0).any():raise ValueError('Invalid multinomial counts')
    if not torch.equal(target,target.round()) or not torch.equal(n_trials,n_trials.round()):raise ValueError('Multinomial counts must be integers')
    if not torch.equal(target.sum(1),n_trials):raise ValueError('Target count sum differs from trials')
    valid=mask.bool().unsqueeze(1).expand_as(logit)
    if ((torch.isnan(logit)|torch.isposinf(logit))&valid).any():raise FloatingPointError('NaN/+Inf valid multinomial logit')
    # Remove invalid values BEFORE any nonlinear operation, making their
    # probabilities and gradients exactly independent of padded logits.
    clean=torch.where(valid,logit,torch.zeros_like(logit))
    logweights=clean if mode=='logit' else F.logsigmoid(clean)
    weights=logweights.masked_fill(~valid,-torch.inf)
    supported=torch.isfinite(weights).any(2,keepdim=True)
    # Avoid logsumexp(-inf,...,-inf) derivatives; these rows are handled below.
    safe=torch.where(supported,weights,torch.zeros_like(weights))
    logprob=safe-torch.logsumexp(safe,dim=2,keepdim=True)
    counts=target.unsqueeze(1)
    terms=torch.where(counts>0,logprob,torch.zeros_like(logprob))*counts
    alpha=torch.lgamma(n_trials+1)-torch.lgamma(target+1).sum(1)
    nll=-terms.sum(2)-alpha.unsqueeze(1)
    outside=((target>0)&~mask.bool()).any(1).unsqueeze(1)
    impossible=outside|((~supported.squeeze(2))&(n_trials.unsqueeze(1)>0))
    nll=torch.where(n_trials.unsqueeze(1)==0,torch.zeros_like(nll),nll)
    nll=torch.where(impossible,torch.full_like(nll,torch.inf),nll)
    if torch.isnan(nll).any() or torch.isneginf(nll).any():raise FloatingPointError('Invalid multinomial result')
    return nll if reduction=='none' else nll.sum(0) if reduction=='sum' else nll.mean(0)


@contextmanager
def numerical_protocol(events=None):
    """Scope v2 likelihood plus fail-fast guard before legacy nan_to_num.

    Impossible targets remain +inf in the pure mathematical function, but are
    explicit failures at the model boundary, never sanitized into finite loss.
    """
    import model_higen as mh
    old=mh.get_nll_multinomial;old_nan=torch.nan_to_num
    if getattr(old,'_numerics_v2',False):raise RuntimeError('Nested numerical protocol')
    def wrapped(*args,**kwargs):
        result=masked_multinomial(*args,**kwargs)
        if events is not None:
            events['multinomial_calls']=events.get('multinomial_calls',0)+1
            events['nonfinite_results']=events.get('nonfinite_results',0)+int((~torch.isfinite(result)).sum())
        if not torch.isfinite(result).all():raise FloatingPointError('Impossible multinomial target/support: infinite NLL')
        return result
    wrapped._numerics_v2=True
    def strict_nan(value,*args,**kwargs):
        frame=sys._getframe(1)
        if frame.f_code.co_name=='get_nll_avg_level' and frame.f_globals.get('__name__')=='model_higen':
            if not torch.isfinite(value).all():raise FloatingPointError('Nonfinite hierarchy loss BEFORE nan_to_num')
        return old_nan(value,*args,**kwargs)
    mh.get_nll_multinomial=wrapped;torch.nan_to_num=strict_nan
    try:yield
    finally:mh.get_nll_multinomial=old;torch.nan_to_num=old_nan
