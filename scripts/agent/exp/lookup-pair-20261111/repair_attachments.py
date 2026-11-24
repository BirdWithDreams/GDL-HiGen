import json
from pathlib import Path
import wandb
import time

stage=Path(__file__).resolve().parent
source=stage/'source'
api=wandb.Api(timeout=60)
receipt={}
for arm,run_id in [('original','8d7d589a'),('corrected','b87fa696')]:
    run=api.run(f'zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility/{run_id}')
    assert run.state=='finished'
    directory=source/'results'/arm
    paths=[*sorted(directory.glob('validation_*.json')),
           directory/'evaluations/step_000001280/metrics.json',
           directory/'evaluations/step_000001280/generated_graphs.pickle.xz']
    uploaded=[]
    existing={f.name:f.size for f in run.files()}
    for file in paths:
        name=str(file.relative_to(directory))
        if existing.get(name)==file.stat().st_size:
            uploaded.append(name)
            continue
        result=run.upload_file(str(file),root=str(directory))
        uploaded.append(result.name)
    api.flush()
    check=api.run('/'.join(run.path))
    assert check.state=='finished'
    expected={str(f.relative_to(directory)):f.stat().st_size for f in paths}
    for attempt in range(12):
        api.flush()
        sizes={f.name:f.size for f in api.run('/'.join(run.path)).files()}
        if all(sizes.get(n)==size for n,size in expected.items()):
            break
        time.sleep(2)
    assert all(sizes.get(n)==size for n,size in expected.items()),(expected,sizes)
    receipt[arm]={'run_id':run_id,'state':check.state,'verified_files':uploaded}
    print(arm,'verified',len(uploaded),'files',flush=True)
(stage/'attachment-repair-20261112.json').write_text(json.dumps(receipt,indent=2))
