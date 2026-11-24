import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
x=json.loads((root/'results-20261112.json').read_text())
a,b=(x['runs'][arm] for arm in ('original','corrected'))
assert len(x['matching'])==21 and all(x['matching'].values())
for run in (a,b):
    assert run['state']=='finished' and run['complete']['step']==1280
    assert all(row['step']>0 for row in run['history'])
    keys={k for row in run['history'] for k in row if not k.startswith('_')}
    assert len(keys)==10 # nine metrics plus the x-axis
    for step in (64,320):
        row=next(row for row in run['history'] if row['step']==step and 'loss/validation' in row)
        assert row['loss/validation']==run['early'][str(step)]['scalars']['nll']
    scalars=run['metrics']['scalars']
    assert run['summary']['loss/validation']==scalars['validation/nll']
    for short,key in [('degree','degree'),('clustering','clustering'),('orbits','4orbits'),('spectral','spectral')]:
        assert abs(run['summary'][f'mmd/{short}_x1000']-scalars[f'validation/mmd_{key}_x1000'])<1e-10
ga,gb=[r['metrics']['losses_by_graph']['validation'] for r in (a,b)]
assert [r['file'] for r in ga]==[r['file'] for r in gb]
delta=np.array([v['nll']-u['nll'] for u,v in zip(ga,gb)])
rng=np.random.default_rng(1234)
ci=np.quantile(delta[rng.integers(0,32,(10000,32))].mean(1),[.025,.975])
lines=['# Matched training results: original vs corrected lookup','',
'Job74646 completed successfully in15m51s. Both arms reached the fixed1,280-update endpoint with seed1234. All21 initialization/data/RNG comparisons matched. Same GPU allocation, original128 training graphs,32 validation graphs, physical batch2 and fixed model/optimizer settings. No best-checkpoint selection or additional training.', '',
'## Final metrics','',
'All scores below are lower-is-better. MMD values are multiplied by1,000 and averaged over three sampling seeds,32 generated graphs per seed. Coarse and leaf components sum to twice the full normalized objective.', '',
'| Metric | Original | Corrected | Relative change |','|---|---:|---:|---:|']
for label,key in [('Training evaluation NLL','loss/train_eval'),('Validation NLL','loss/validation'),
    ('Validation coarse NLL','loss/validation_coarse'),('Validation leaf NLL','loss/validation_leaf'),
    ('Degree MMD ×1000','mmd/degree_x1000'),('Clustering MMD ×1000','mmd/clustering_x1000'),
    ('Orbit MMD ×1000','mmd/orbits_x1000'),('Spectral MMD ×1000','mmd/spectral_x1000')]:
    u,v=a['summary'][key],b['summary'][key]
    lines.append(f'| {label} | {u:.6f} | {v:.6f} | {100*(v/u-1):+.2f}% |')
lines+=['','## Validation trajectory','','| Update | Original | Corrected |','|---:|---:|---:|']
for step in (64,320,1280):
    vals=[r['early'][str(step)]['scalars']['nll'] if step<1280 else r['summary']['loss/validation'] for r in (a,b)]
    lines.append(f'| {step} | {vals[0]:.6f} | {vals[1]:.6f} |')
lines+=['',f'Corrected validation NLL improves on {int((delta<0).sum())}/32 graphs. Mean paired change = {delta.mean():.6f}; descriptive graph-bootstrap95% interval [{ci[0]:.6f}, {ci[1]:.6f}]. This resamples validation graphs conditional on these two trained models; it does not measure uncertainty across training seeds.','',
'## Sampling consistency','','| Sampling seed | Degree original → corrected | Clustering original → corrected | Orbit original → corrected | Spectral original → corrected |','|---:|---:|---:|---:|---:|']
for u,v in zip(a['metrics']['replicates'],b['metrics']['replicates']):
    assert u['seed']==v['seed']
    pairs=[f"{1000*u['scores']['validation'][m]:.3f} → {1000*v['scores']['validation'][m]:.3f}" for m in ('mmd_degree','mmd_clustering','mmd_4orbits','mmd_spectral')]
    lines.append('| '+str(u['seed'])+' | '+' | '.join(pairs)+' |')
lines+=['','Degree and orbit metrics improve for all three sampling seeds. Clustering and spectral metrics improve for two seeds and worsen for one; their mean changes are small. Three sampling seeds do not substitute for three training-seed replications.','',
'## Interpretation','',
'The matched intervention provides evidence that this bug harms early learning in this seed/configuration. Fixing it substantially improves degree MMD and moderately improves orbit MMD, despite only a0.75% full-validation-loss gain. Coarse loss improves13.9%; leaf loss slightly worsens0.31%. This updates the earlier frozen-checkpoint assessment: unchanged inference-only scores did not imply negligible training damage.','',
'The result supports the bug as a contributor. It does not establish that it explains the full reproduction gap, guarantees a benefit across seeds, or would recover paper scores at96,000 updates. One short paired training run cannot settle those questions.','',
'## W&B verification','',
f"[Original run]({a['url']}) · [Corrected run]({b['url']})",'',
'Both runs are finished, each has23 history rows, exactly nine scalar metrics plus step, and no step-zero scalar rows. Step-zero validation (~7.575e10 for both) remains in saved evaluation files. Online validation values and all final MMD values match the saved evaluation JSON.','',
'The SDK artifact upload failed with Invalid Client ID digest even though scalar logging succeeded. A direct evaluation-file upload was attempted, but subsequent run-file listings did not confirm attachment. Treat the attachments as missing; authoritative evaluation outputs remain on Piz and the full metric/per-graph snapshot is saved locally in results-20261112.json. The full source/protocol bundle was excluded from this repair after automatic approval review rejected that broader upload. No metrics, checkpoints, model weights or additional runs were created or changed by the repair.','',
'Full evidence is saved in results-20261112.json; generated graph archives and per-graph outputs remain on Piz and remain available for retrieval.']
(root/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('Verified scalar histories, 21 matching controls, and final metric equality.')
