import json,re,statistics
from pathlib import Path
from datetime import datetime
p=Path('/workspace/higen-sbm-repro-next/exp/sbm-higen-fresh-20261106-error.log')
epochs=[(int(e),datetime.strptime(t,'%Y-%m-%d %H:%M:%S,%f')) for t,e in re.findall(r'(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}).*?\*{5,} NLL Loss @ epoch (\d+)=',p.read_text(errors='replace'))]
durations=[(e,(t-p_t).total_seconds()) for (p_e,p_t),(e,t) in zip(epochs,epochs[1:]) if e==p_e+1]
result={}
for limit in (500,1000,1500,5000):
    values=[v for e,v in durations if e<=limit]
    result[str(limit)]={'count':len(values),'mean_seconds':statistics.mean(values),'median_seconds':statistics.median(values),'observed_hours':sum(values)/3600}
print(json.dumps(result))
