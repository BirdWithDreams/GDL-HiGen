"""Narrow step-50 follow-up; parent GPS BN localization and FP64 control.

The original diagnostic/source files and completed first-pass results stay intact.
"""
import copy
import json
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import diagnose as d

EXTRA=['batch_parent_all','batch_parent_gps_layers','batch_parent_rwse',
       'batch_parent_gps_layer0','batch_parent_gps_after0','batch_parent_first_attention_bn']


class ExtendedObserve(d.Observe):
    def select_bn(self,name):
        parent='gnn_parent_mdl' in name
        layers=parent and '.GNN_model.layers.' in name
        if self.mode=='batch_parent_all':return parent
        if self.mode=='batch_parent_gps_layers':return layers
        if self.mode=='batch_parent_rwse':return parent and '.node_encoder_ls.1.raw_norm' in name
        if self.mode=='batch_parent_gps_layer0':return layers and '.layers.0.' in name
        if self.mode=='batch_parent_gps_after0':return layers and '.layers.0.' not in name
        if self.mode=='batch_parent_first_attention_bn':return parent and name.endswith('.layers.0.norm1_attn')
        return super().select_bn(name)

    def multinomial(self,original):
        observed=super().multinomial(original)
        def wrapped(logit,target,n_trials,reduction,mask,mode='logit'):
            before=logit.detach().double().clone()
            out=observed(logit,target,n_trials,reduction,mask,mode=mode)
            if self.scope and mode=='logit':
                shifted=before-before.max(dim=2,keepdim=True).values
                alpha=torch.lgamma(n_trials.double()+1)-torch.lgamma(target.double()+1).sum(dim=1)
                # Deliberately keep the original all-column max and additive EPS.
                legacy64=n_trials.double().unsqueeze(1)*torch.log((shifted.exp()*mask.unsqueeze(1)).sum(dim=2)+d.mh.EPS)
                legacy64-=(shifted*target.double().unsqueeze(1)).sum(dim=2)+alpha.unsqueeze(1)
                self.scope['legacy64_component']=legacy64
                self.events[-1]['legacy_formula_float64_nll']=legacy64
                self.events[-1]['legacy_fp64_minus_original_fp32']=d.stats(legacy64-out.double())
            return out
        return wrapped

    def capture_mixture(self,locals_):
        super().capture_mixture(locals_)
        if self.scope and 'legacy64_component' in self.scope:
            nlls=locals_['nlls'].detach().double();alpha=locals_['log_alpha_reduced'].detach().double()
            old=dict(self.scope['components'])['multinomial'].double()
            self.scope['legacy64_mixture']=-torch.logsumexp(alpha-(nlls+self.scope['legacy64_component']-old),dim=1)

    def capture_normalization(self,locals_,returned):
        super().capture_normalization(locals_,returned)
        if self.scope and 'legacy64_mixture' in self.scope:
            row=self.normalizations[-1]
            row['legacy_formula_fp64_scalar_loss']=float((row['target_weights_before_graph_average']*self.scope['legacy64_mixture']).sum()/row['graph_denominator'])

    def __enter__(self):
        result=super().__enter__()
        for name,module in self.model.named_modules():
            if isinstance(module,torch.nn.modules.batchnorm._BatchNorm) and 'gnn_parent_mdl' in name and 'sign_inv_net' not in name:
                self.hooks.append(module.register_forward_pre_hook(self.bn_hook(name)))
        return result

    def report(self):
        report=super().report();report['all_recorded_batchnorm_statistics']=self.bn
        report['signnet_batchnorm']=[row for row in self.bn if 'sign_inv_net' in row['module']]
        return report


def main():
    torch.set_num_threads(1)
    output=d.HERE/'follow-up-step50'
    if output.exists():raise FileExistsError('Never overwrite diagnostic output')
    run=d.ROOT/'exp/protocol-engineering/ws0-width64-smoke100'
    guards={str(p):d.digest(p) for p in run.rglob('*') if p.is_file()}
    c,bank,metadata=d.build_bank(run)
    previous=json.loads((d.HERE/'results/target-bank.json').read_text())
    if metadata['bank_fingerprint']!=previous['bank_fingerprint']:raise AssertionError('Follow-up inputs differ')
    model=d.mh.Graph_Gen_MultiLevels(c);state=d.trusted_load(run/'checkpoints/step_00000050.pt');model.load_state_dict(state['model'])
    output.mkdir();summary=[];original=d.Observe
    d.MODES.extend(EXTRA);d.Observe=ExtendedObserve
    try:
        for mode in ['eval']+EXTRA:
            report=d.run_pass(model,bank,metadata,mode)
            if mode=='eval' and abs(report['validation_loss']-49.080334981282554)>1e-12:raise AssertionError('Extended hook parity failed')
            corrected=sum(r['shadow_fp64_multinomial_scalar_loss'] for b in report['batches'] for r in b['loss_components'])/12
            legacy64=sum(r['legacy_formula_fp64_scalar_loss'] for b in report['batches'] for r in b['loss_components'])/12
            d.write_json(output/(mode+'.json'),report)
            row=dict(mode=mode,loss=report['validation_loss'],same_legacy_formula_fp64=legacy64,masked_logsumexp_fp64=corrected)
            summary.append(row);print(row,flush=True)
    finally:d.Observe=original
    if any(d.digest(Path(p))!=sha for p,sha in guards.items()):raise AssertionError('Source artifacts changed')
    d.write_json(output/'summary.json',summary);d.save_csv(output/'summary.csv',summary)
    d.write_json(output/'verification.json',dict(historical_files_unchanged=True,same_target_bank=True,
                   forward_count=42,backward_calls=0,training_updates=0,generated_graphs=0,
                   parent_diagnostic_sha256=d.digest(d.HERE/'diagnose.py'),script_sha256=d.digest(Path(__file__))))


if __name__=='__main__':main()
