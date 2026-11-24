"""Download the full (unsampled) W&B history of the three backbone-ablation runs.

Usage: python fetch_wandb_history.py OUTPUT_JSON
Needs W&B credentials (run on Piz, where ~/.netrc holds them, or locally after `wandb login`).
Writes {arm: {"id", "name", "state", "rows": [ {key: value, ...}, ... ]}}.
"""
import json
import math
import sys

import wandb

PROJECT = 'zhuraa-usi-universit-della-svizzera-italiana/higen-reproducibility'
RUNS = {'graphgps': '39332cf8', 'grit': '2f969c5f', 'gatedgcnplus': 'c0281f7d'}


def clean(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value if isinstance(value, (int, float, str, bool)) or value is None else None


def main(path):
    api = wandb.Api(timeout=60)
    out = {}
    for arm, run_id in RUNS.items():
        run = api.run(f'{PROJECT}/{run_id}')
        rows = [{k: clean(v) for k, v in row.items() if clean(v) is not None}
                for row in run.scan_history(page_size=2000)]
        out[arm] = {'id': run_id, 'name': run.name, 'state': run.state, 'rows': rows}
        print(arm, run.name, run.state, len(rows), 'rows', flush=True)
    with open(path, 'w') as handle:
        json.dump(out, handle)


if __name__ == '__main__':
    main(sys.argv[1])
