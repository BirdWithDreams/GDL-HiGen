from pathlib import Path
import json
root=Path(__file__).resolve().parent/'source/results'
for step in (1920,2560,3200,3840,4480):
    paths=[root/arm/f'validation_{step:06d}.json' for arm in ('original','corrected')]
    if all(p.exists() for p in paths):
        vals=[json.loads(p.read_text())['scalars'] for p in paths]
        print(json.dumps({'step':step,'original':vals[0]['nll'],'corrected':vals[1]['nll'],'relative_percent':100*(vals[1]['nll']/vals[0]['nll']-1),'coarse':[v['level_0/community_nll'] for v in vals]}))
for arm in ('original','corrected'):
    print(arm,(root/arm/'latest.json').read_text())
