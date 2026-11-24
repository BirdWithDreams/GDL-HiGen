import json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
x=json.loads((root/'results-20261112.json').read_text())
base=json.loads((root.parent/'lookup-pair-20261111/results-20261112.json').read_text())
a,b=[x['runs'][arm] for arm in ('original','corrected')]
assert len(x['matching'])==56 and all(x['matching'].values())
for arm,r in x['runs'].items():
    assert r['id']==base['runs'][arm]['id']
    for oldrow in base['runs'][arm]['history']:
        row=next(v for v in r['history'] if v['_step']==oldrow['_step'])
        assert all(row.get(k)==v for k,v in oldrow.items() if not k.startswith('_')), 'Baseline history changed'
    assert r['state']=='finished' and r['complete']['step']==4800
    assert r['resume_verification']['model_optimizer_rng_exact']
    assert r['config']['target_steps']==4800
    assert all(row['step']>0 for row in r['history'])
    keys={k for row in r['history'] for k in row if not k.startswith('_')}
    assert len(keys)==10,keys
    for step in (1920,2560,3200,3840,4480):
        row=next(row for row in r['history'] if row['step']==step and 'loss/validation' in row)
        assert row['loss/validation']==r['early'][str(step)]['scalars']['nll']
    assert abs(r['summary']['loss/validation']-r['metrics']['scalars']['validation/nll'])<1e-12
    for short,key in [('degree','degree'),('clustering','clustering'),('orbits','4orbits'),('spectral','spectral')]:
        assert abs(r['summary'][f'mmd/{short}_x1000']-r['metrics']['scalars'][f'validation/mmd_{key}_x1000'])<1e-10
lines=['# Matched lookup continuation: 4,800-step results','','Both runs resumed their 1,280-step checkpoints with exact model, optimizer and RNG restoration checks. All 56 continuation synchronization checks matched. Same seed1234, fixed endpoint, unchanged data/model/training settings, no checkpoint selection. The continuation used one blas2g GPU slice for both arms; initial training used blas1g.','','All scores below are lower-is-better. MMD is multiplied by1,000 and averaged over seeds1234/2345/3456,32 generated graphs each.','','| Metric | Original1280 | Corrected1280 | Original4800 | Corrected4800 | Corrected vs original at4800 |','|---|---:|---:|---:|---:|---:|']
for label,key in [('Train evaluation NLL','loss/train_eval'),('Validation NLL','loss/validation'),('Coarse validation NLL','loss/validation_coarse'),('Leaf validation NLL','loss/validation_leaf'),('Degree MMD','mmd/degree_x1000'),('Clustering MMD','mmd/clustering_x1000'),('Orbit MMD','mmd/orbits_x1000'),('Spectral MMD','mmd/spectral_x1000')]:
    v=[base['runs'][arm]['summary'][key] for arm in ('original','corrected')]+[r['summary'][key] for r in (a,b)]
    lines.append('| '+label+' | '+' | '.join(f'{z:.6f}' for z in v)+f' | {100*(v[3]/v[2]-1):+.2f}% |')
lines+=['','## Validation trajectory','','| Step | Original | Corrected | Change |','|---:|---:|---:|---:|']
for step in (1280,1920,2560,3200,3840,4480,4800):
    v=[base['runs'][arm]['summary']['loss/validation'] for arm in ('original','corrected')] if step==1280 else [r['summary']['loss/validation'] if step==4800 else r['early'][str(step)]['scalars']['nll'] for r in (a,b)]
    lines.append(f'| {step} | {v[0]:.6f} | {v[1]:.6f} | {100*(v[1]/v[0]-1):+.2f}% |')
ga,gb=[r['metrics']['losses_by_graph']['validation'] for r in (a,b)]
assert [r['file'] for r in ga]==[r['file'] for r in gb]
delta=np.array([v['nll']-u['nll'] for u,v in zip(ga,gb)])
rng=np.random.default_rng(1234)
ci=np.quantile(delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(1),[.025,.975])
lines+=['',f'Corrected loss improves on{int((delta<0).sum())}/32 validation graphs; mean paired delta{delta.mean():.6f}; descriptive graph-bootstrap95% interval[{ci[0]:.6f},{ci[1]:.6f}]. This conditions on the two trained models and is not training-seed uncertainty.','','## Sampling replicates','','| Seed | Degree original / corrected | Clustering | Orbit | Spectral |','|---:|---:|---:|---:|---:|']
for u,v in zip(a['metrics']['replicates'],b['metrics']['replicates']):
    assert u['seed']==v['seed']
    vals=[f"{1000*u['scores']['validation'][m]:.4f} / {1000*v['scores']['validation'][m]:.4f}" for m in ('mmd_degree','mmd_clustering','mmd_4orbits','mmd_spectral')]
    lines.append('| '+str(u['seed'])+' | '+' | '.join(vals)+' |')
lines+=['','## Generated structure at 4,800 steps','','| Mean statistic | Original | Corrected |','|---|---:|---:|']
for key,u in a['metrics']['scalars'].items():
    if key.startswith('generation/'):
        v=b['metrics']['scalars'][key]
        lines.append(f'| {key[11:]} | {u:.6f} | {v:.6f} |')
lines+=['','These are generated-sample summaries, not additional quality scores. Sampling seeds are matched but stochastic generation can consume different numbers of draws as the sampled graph structures diverge.','','## Tracking verification','']
for arm,r in x['runs'].items():
    files=[f for f in r['files'] if f['name'].startswith(('evaluations/','validation_')) and f['size']>0]
    lines.append(f"- [{arm}]({r['url']}): finished, same ID, {len(r['history'])} history rows, nine scalar metrics plus step, {len(files)} nonempty evaluation files confirmed. Saved endpoint values agree with W&B.")
lines+=['','This is one matched training seed and a short continuation. It can show causal sensitivity to the lookup bug in this configuration, but cannot establish recovery of paper scores or quantify the fraction of the entire reproduction gap explained by the bug. No exact paper-reproduction claim is made.']
(root/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('\n'.join(lines))
