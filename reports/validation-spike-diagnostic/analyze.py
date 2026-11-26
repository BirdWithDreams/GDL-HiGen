"""Pure postprocessing of diagnostic records and saved optimizer tensors."""
from collections import defaultdict,Counter
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import diagnose as d
import torch


def table(headers,rows):
    return '| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+''.join('| '+' | '.join(map(str,row))+' |\n' for row in rows)


def main():
    out=d.HERE/'analysis'
    if out.exists():raise FileExistsError('Never overwrite analysis output')
    out.mkdir();totals=[];levels=[];components=[];numerics=[];sources=[];denominators=[]
    run=d.ROOT/'exp/protocol-engineering/ws0-width64-smoke100'
    c,_,_=d.build_bank(run)  # targets only; no model forwards
    for path in sorted((d.HERE/'results').glob('step-*.json')):
        step=int(path.name.split('-')[1]);record=json.loads(path.read_text());mode=record['mode']
        terms=defaultdict(float);branch=defaultdict(float);by_source=defaultdict(float);counts=Counter();errors=[];shadow=0.
        for batch in record['batches']:
            for row in batch['levels']:
                branch[(row['level'],'community')]+=row['community']/12
                branch[(row['level'],'bipartite')]+=row['bipartite']/12
            for row in batch['loss_components']:
                shadow+=row['shadow_fp64_multinomial_scalar_loss']/12
                denominators.append(dict(step=step,mode=mode,batch=batch['batch_id'],level=row['level'],kind=row['kind'],
                                         source_ids=batch['source_ids'],graph_denominator=row['graph_denominator'],
                                         nonzero_part_counts=row['nonzero_part_counts'],sampled_targets_per_part=row['sampled_targets_per_part'],
                                         leaf_edge_denominators=row['leaf_edge_denominators']))
                errors.append(abs(row['normalized_decomposition_error']))
                for term,values in row['per_graph_contribution_to_model_loss'].items():
                    terms[(row['level'],row['kind'],term)]+=sum(values)/6
                    for source,value in zip(batch['source_ids'],values):by_source[source]+=value/6
            for event in batch['operations']:
                if event['operation']=='before_nan_to_num':
                    for name in ['nan','positive_inf','negative_inf']:counts['raw_before_sanitization_'+name]+=event['statistics'][name]
                if 'nll' in event:
                    for name in ['nan','positive_inf','negative_inf']:counts['raw_component_'+name]+=event['nll'][name]
                if event['operation']=='multinomial':
                    for key in ['positive_count_probability_sums_below_eps','padding_dominates_valid_max','positive_target_exp_underflow','positive_target_outside_mask']:counts[key]+=event[key]
        levels.extend(dict(step=step,mode=mode,level=level,branch=kind,contribution=value) for (level,kind),value in branch.items())
        components.extend(dict(step=step,mode=mode,level=level,branch=kind,component=term,contribution=value) for (level,kind,term),value in terms.items())
        sources.extend(dict(step=step,mode=mode,source_id=source,contribution_to_validation_mean=value,
                            normalized_graph_total=value*12) for source,value in by_source.items())
        numerics.append(dict(step=step,mode=mode,**counts))
        values=sorted(by_source.values(),reverse=True)
        totals.append(dict(step=step,mode=mode,validation_loss=record['validation_loss'],
                           source_contribution_sum=sum(by_source.values()),max_decomposition_error=max(errors),
                           shadow_masked_logsumexp_loss=shadow,largest_graph_share=values[0]/sum(values),
                           top_three_graph_share=sum(values[:3])/sum(values),
                           start_rng_sha256=record['start_rng_sha256'],end_rng_sha256=record['end_rng_sha256']))
    for name,rows in [('totals',totals),('level-contributions',levels),('component-contributions',components),
                      ('numerical-counts',numerics),('per-source',sources),('normalization-denominators',denominators)]:
        d.save_csv(out/(name+'.csv'),rows);d.write_json(out/(name+'.json'),rows)
    comparisons=[]
    for step in [25,50,75,100]:
        lookup={r['mode']:r for r in totals if r['step']==step}
        comparisons.append([step]+[f'{lookup[mode]["validation_loss"]:.9f}' for mode in d.MODES])
    (out/'checkpoint-comparison.md').write_text(table(['Step']+d.MODES,comparisons))
    # Independent parameter-space evidence only; NOT newly computed gradients.
    states={s:d.trusted_load(run/f'checkpoints/step_{s:08d}.pt') for s in [25,50,75,100]}
    model=d.mh.Graph_Gen_MultiLevels(c);model.load_state_dict(states[100]['model']);parameter_names=list(model.named_parameters())
    proxy=[]
    for start,end in [(25,50),(50,75),(75,100)]:
        a,b=states[start],states[end];beta=b['optimizer']['param_groups'][0]['betas'][1];groups=defaultdict(float)
        for (name,_),pid in zip(parameter_names,b['optimizer']['param_groups'][0]['params']):
            if pid not in b['optimizer']['state']:continue
            increment=float((b['optimizer']['state'][pid]['exp_avg_sq'].double()-beta**(end-start)*a['optimizer']['state'][pid]['exp_avg_sq'].double()).sum())
            group='.'.join(name.split('.')[:3]);groups[group]+=increment
            if 'gnn_parent_mdl' in name and 'sign_inv_net' in name:groups['SUBSET:parent_SignNet']+=increment
        total=sum(value for key,value in groups.items() if not key.startswith('SUBSET:'))
        proxy.extend(dict(start=start,end=end,module=key,discounted_second_moment_increment=value,
                          share_of_total=value/total,warning='Stored Adam squared-gradient proxy, NOT current per-module gradient norm') for key,value in groups.items())
    d.save_csv(out/'optimizer-gradient-proxy.csv',proxy)
    roots=[json.loads(p.read_text()) for p in (d.HERE/'results').glob('step-*.json')]
    follow=[json.loads(p.read_text()) for p in (d.HERE/'follow-up-step50').glob('*.json') if p.name not in ['summary.json','verification.json']]
    starts={r['start_rng_sha256'] for r in roots+follow}
    inputbanks={r['target_bank_sha256'] for r in roots+follow}
    original_verification=json.loads((d.HERE/'results/verification.json').read_text())
    unchanged=all(d.digest(Path(path))==sha for path,sha in original_verification['guarded_files'].items())
    old=json.loads((d.ROOT/'reports/evaluation-audit/results-v2/integrity.json').read_text())['guarded_files']
    historical_changed=[p for p,sha in old.items() if d.digest(d.ROOT/p)!=sha]
    if not unchanged or historical_changed:raise AssertionError('Historical input changed')
    if len(starts)!=1 or len(inputbanks)!=1:raise AssertionError('Comparison inputs/RNG mismatch')
    if any(not b['parameters_buffers_unchanged'] for r in roots+follow for b in r['batches']):raise AssertionError('Model state mutated')
    d.write_json(out/'verification.json',dict(historical_run_unchanged=unchanged,historical_archive_files_checked=len(old),
                historical_archive_files_changed=historical_changed,all_passes_same_targets_and_rng=True,
                all_recorded_parameters_buffers_unchanged=True,main_forwards=108,followup_forwards=42,
                backward_calls=0,optimizer_updates=0,generated_graphs=0,
                maximum_decomposition_error=max(r['max_decomposition_error'] for r in totals)))
    print((out/'checkpoint-comparison.md').read_text())
    print('Original eval numerical counts:',[r for r in numerics if r['mode']=='eval'])
    print('Original eval source concentration:',[r for r in totals if r['mode']=='eval'])


if __name__=='__main__':main()
