import json
from pathlib import Path
import numpy as np
root=Path('exp/plateau-investigation')
structure=json.loads((root/'plateau-structures/structures.json').read_text())
summary=[r for r in structure if r['source']!='generated']
for epoch in [250,1000,2000,5000]:
    rows=[r for r in structure if r.get('epoch')==epoch]
    summary.append({'source':'generated','epoch':epoch,'graphs':sum(r['graphs'] for r in rows),**{key:float(np.mean([r[key] for r in rows])) for key in rows[0] if key not in ['source','epoch','seed','graphs']}})
print(json.dumps(summary,indent=2))
samplers={}
for policy in ['released','ancestral']:
    rows=json.loads((root/f'plateau-sampling-{policy}/sampling.json').read_text())
    samplers[policy]={metric:float(np.mean([r['metrics'][metric] for r in rows])) for metric in rows[0]['metrics']}
print('SAMPLERS',json.dumps(samplers))
(root/'structure_means.json').write_text(json.dumps(summary,indent=2))
(root/'sampler_means.json').write_text(json.dumps(samplers,indent=2))

