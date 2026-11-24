"""Process-local leaf posterior-usage intervention; no production module edits."""
import copy
import hashlib
import math
from contextlib import contextmanager
import numpy as np
import torch
import model_higen as mh
from run_lookup_pair import rng_state,set_rng

def usage_penalty(component_nll,alpha,graph_ids):
    log_pi=alpha.double().log_softmax(-1)
    log_r=(log_pi-component_nll.double()).log_softmax(-1)
    graphs,inverse,counts=torch.unique(graph_ids,return_inverse=True,return_counts=True)
    log_w=-math.log(len(graphs))-counts[inverse].double().log()
    log_mean=torch.logsumexp(log_r+log_w[:,None],dim=0)
    kl=-math.log(log_r.shape[1])-log_mean.mean()
    assert torch.isfinite(kl) and kl>=-1e-10
    return kl,log_pi,log_r,log_w,log_mean

def normalized_entropy(log_r,log_w):
    return -(log_w.exp()*(log_r.exp()*log_r).sum(-1)).sum()/math.log(log_r.shape[-1])

def synthetic_checks():
    balanced=torch.zeros(4,20,dtype=torch.float64,requires_grad=True)
    nll=torch.ones_like(balanced,requires_grad=True)
    ids=torch.tensor([0,0,1,1])
    kl,*_=usage_penalty(nll,balanced,ids)
    assert abs(float(kl))<1e-12
    collapsed=torch.full((4,20),-200.,dtype=torch.float64,requires_grad=True)
    with torch.no_grad():collapsed[:,3]=0
    k,*_=usage_penalty(nll,collapsed,ids)
    ga,gn=torch.autograd.grad(k,(collapsed,nll))
    assert torch.isfinite(ga).all() and torch.isfinite(gn).all()
    assert ga[:,3].min()>0 and ga[:,0].max()<0 and gn[:,0].min()>0
    # Repeating one graph's identical rows must not change graph-equal weighting.
    _,_,_,w,_=usage_penalty(torch.zeros(4,20),torch.zeros(4,20),torch.tensor([0,1,1,1]))
    assert torch.allclose(w.exp(),torch.tensor([.5,1/6,1/6,1/6],dtype=torch.float64))
    uniform=torch.zeros(4,20,dtype=torch.float64).log_softmax(-1)
    weights=torch.full((4,),-math.log(4),dtype=torch.float64)
    assert abs(float(normalized_entropy(uniform,weights))-1)<1e-12
    logits=torch.zeros(4,20,dtype=torch.float64,requires_grad=True)
    with torch.no_grad():logits[:,0]=2
    entropy=normalized_entropy(logits.log_softmax(-1),weights)
    grad=torch.autograd.grad(entropy,logits)[0]
    assert 0<float(entropy)<1 and grad[:,0].max()<0 and grad[:,1:].min()>0
    sharp=torch.full((4,20),-1000.,dtype=torch.float64);sharp[:,0]=0
    assert float(normalized_entropy(sharp.log_softmax(-1),weights))<1e-12
    return {'entropy_uniform':float(normalized_entropy(uniform,weights)), 'entropy_finite_gradient':True,'balanced_kl':float(kl.detach()),'collapsed_kl':float(k.detach()),'dead_gate_gradient':float(ga[0,0]),'dead_nll_gradient':float(gn[0,0])}

@contextmanager
def unchanged_state(model,dataset,stream):
    random_state=rng_state()
    dataset_state=copy.deepcopy(dataset.np_rand.get_state())
    stream_state=copy.deepcopy(stream.state_dict())
    buffers=[(v,v.detach().clone()) for v in model.buffers()
             if not isinstance(v,torch.nn.parameter.UninitializedBuffer)]
    modes=[(m,m.training) for m in model.modules()]
    try:yield
    finally:
        with torch.no_grad():
            for value,saved in buffers:value.copy_(saved)
        for m,mode in modes:m.training=mode
        dataset.np_rand.set_state(dataset_state);stream.load_state_dict(stream_state)
        set_rng(random_state)

def input_digest(batch):
    h=hashlib.sha256()
    for level in batch:
        for graph in level:
            if graph is None:continue
            for name in ('label','num_aug_edges','part_id','parent_node_id','bch_hg','num_leafedges','num_nodes_of_part','edge_index'):
                value=getattr(graph,name,None)
                if isinstance(value,torch.Tensor):
                    h.update(name.encode());h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()

class MixtureMonitor:
    def __init__(self,model,coefficient,entropy_coefficient=0.):
        self.model,self.coefficient=model,coefficient
        self.entropy_coefficient=entropy_coefficient
        self.enabled=True;self.capture={};self.active=False
        self.leaf=model.graph_gen_levels[-1].link_pred_part
        assert self.leaf.dist=='mix_Bernouli' and not self.leaf.to_model_selfedge
        self.original_mix=mh.get_mixture_nll
        self.original_part=self.leaf.get_loss_gen_part
        self.original_avg=self.leaf.get_nll_avg_level
        def part(*a,**kw):
            self.active=True
            try:return self.original_part(*a,**kw)
            finally:self.active=False
        def mixture(*a,**kw):
            result=self.original_mix(*a,**kw)
            if self.active and self.enabled:
                assert 'component' not in self.capture,'Multiple leaf mixture calls'
                self.capture.update(component=kw['nlls'],alpha=kw['log_alpha'])
            return result
        def average(nll,g,part_bipart,**kw):
            result=self.original_avg(nll,g,part_bipart,**kw)
            if self.enabled:
                assert part_bipart=='part'
                self.capture.update(graph=g,leaf_nll=result)
                values=usage_penalty(self.capture['component'],self.capture['alpha'],g.bch_hg)
                self.capture.update(zip(('kl','log_pi','log_r','log_w','log_mean_r'),values))
                self.capture['entropy']=normalized_entropy(self.capture['log_r'],self.capture['log_w'])
            return result
        def theta_hook(m,a,o):
            if self.enabled:self.capture['theta']=o
        self.leaf.get_loss_gen_part=part;self.leaf.get_nll_avg_level=average
        mh.get_mixture_nll=mixture
        self.handles=[self.leaf.model_theta.register_forward_hook(theta_hook),
            model.register_forward_pre_hook(lambda *a:self.capture.clear()),
            model.register_forward_hook(self._output)]
    def _output(self,module,args,output):
        if not self.enabled:return output
        assert 'kl' in self.capture,'Missing leaf posterior'
        pair=isinstance(output,tuple)
        base=output[0] if pair else output
        self.capture['base']=base
        total=base+self.coefficient*self.capture['kl'] if module.training and self.coefficient else base
        if module.training and self.entropy_coefficient:
            total=total+self.entropy_coefficient*self.capture['entropy']
        if pair:
            components={**output[1],'objective_unregularized':base.detach(),'usage_kl':self.capture['kl'].detach(),'normalized_entropy':self.capture['entropy'].detach()}
            return total,components
        return total
    def release(self):self.capture.clear()
    def stats(self):
        c=self.capture;g=c['graph']
        pi,r=c['log_pi'].detach().exp(),c['log_r'].detach().exp()
        w=c['log_w'].detach().exp();bar_r=(r*w[:,None]).sum(0);bar_pi=(pi*w[:,None]).sum(0)
        entropy=lambda p:float(-(p*p.clamp_min(1e-300).log()).sum())
        z=torch.cat([c['theta'][:n,i,:] for i,n in enumerate(g.num_aug_edges.tolist())],dim=0).detach().double()
        p=z.sigmoid();prior=torch.repeat_interleave(pi,g.num_aug_edges,dim=0)
        marginal=(p*prior).sum(1);y=g.label.detach().double()
        rows=c['component'].shape[0]
        return {'normalized_entropy':float(c['entropy'].detach()),'weighted_entropy_penalty':self.entropy_coefficient*float(c['entropy'].detach()),
            'component_nll_mean':(c['component'].detach().double()*w[:,None]).sum(0).cpu().tolist(),
            'usage_kl':float(c['kl'].detach()),'base_nll':float(c['base'].detach()),
            'leaf_nll':float(c['leaf_nll'].detach()),'weighted_penalty':self.coefficient*float(c['kl'].detach()),
            'prior_usage':bar_pi.cpu().tolist(),'posterior_usage':bar_r.cpu().tolist(),
            'prior_effective':math.exp(entropy(bar_pi)),'posterior_effective':math.exp(entropy(bar_r)),
            'prior_max':float(bar_pi.max()),'posterior_max':float(bar_r.max()),
            'prior_row_entropy':float(-(pi*c['log_pi'].detach()).sum(1).mean()),
            'posterior_row_entropy':float(-(r*c['log_r'].detach()).sum(1).mean()),
            'best_expert_counts':torch.bincount(c['component'].detach().argmin(1),minlength=20).cpu().tolist(),
            'gate_winner_counts':torch.bincount(pi.argmax(1),minlength=20).cpu().tolist(),
            'component_probability_rms_difference':float((p.var(1,unbiased=False).mean()*40/19).sqrt()),
            'edge_error':float(((marginal>=.5)!=(y==1)).double().mean()),
            'confident_wrong_99':float((((marginal>.99)&(y==0))|((marginal<.01)&(y==1))).double().mean()),
            'rows':rows,'candidate_edges':len(y)}
    def head_parameters(self):
        return (self.leaf.model_theta.model[-1].weight,self.leaf.model_theta.model[-1].bias,
                self.leaf.model_alpha.model[-1].weight,self.leaf.model_alpha.model[-1].bias)
    def gradients(self):
        params=self.head_parameters()
        base=torch.autograd.grad(self.capture['base'],params,retain_graph=True,allow_unused=True)
        auxiliary=torch.autograd.grad(self.capture['kl'],params,retain_graph=True,allow_unused=True)
        entropy_grad=torch.autograd.grad(self.capture['entropy'],params,retain_graph=True,allow_unused=True)
        assert all(v is not None and torch.isfinite(v).all() for v in entropy_grad)
        def norms(values):
            return {'theta':(values[0].square().sum(1)+values[1].square()).sqrt().detach().cpu().tolist(),
                    'alpha':(values[2].square().sum(1)+values[3].square()).sqrt().detach().cpu().tolist()}
        assert all(v is not None and torch.isfinite(v).all() for v in base+auxiliary)
        dot=sum((u*v).sum() for u,v in zip(base,auxiliary))
        norm_b=sum(v.square().sum() for v in base).sqrt()
        norm_a=sum(v.square().sum() for v in auxiliary).sqrt()
        return {'entropy_unweighted':norms(entropy_grad),'entropy_head_norm':float(sum(v.square().sum() for v in entropy_grad).sqrt()),'likelihood':norms(base),'auxiliary_unweighted':norms(auxiliary),
                'likelihood_head_norm':float(norm_b),'auxiliary_head_norm':float(norm_a),
                'head_gradient_cosine':float(dot/(norm_b*norm_a+1e-30))}
    def check_masked_bce(self):
        g=self.capture['graph'];theta=self.capture['theta'];cursor=0;expected=[]
        for i,n in enumerate(g.num_aug_edges.tolist()):
            z=theta[:n,i,:].double().clamp(-1e6,1e6)
            y=g.label[cursor:cursor+n].double();cursor+=n
            assert ((y==0)|(y==1)).all()
            expected.append((torch.logaddexp(torch.zeros_like(z),z)-y[:,None]*z).sum(0))
        expected=torch.stack(expected);actual=self.capture['component'].double()
        torch.testing.assert_close(actual,expected,rtol=2e-6,atol=2e-4)
        return float((actual-expected).abs().max())
