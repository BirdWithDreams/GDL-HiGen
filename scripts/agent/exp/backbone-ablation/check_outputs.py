"""Integrity check of backbone-ablation outputs after the 2026-11-22 disk-quota failure (read-only).

Usage (on Piz, repository .venv): python check_outputs.py RESULTS_DIR [RESULTS_DIR ...]
For every arm folder it loads each checkpoint (state_latest.pth, step_*.pth), each evaluation's
metrics.json and generated_graphs.pickle.xz, and history.jsonl, and prints one line per file:
OK/BAD, the optimizer step stored inside, and the size. Nothing is modified.
"""
import json
import lzma
from pathlib import Path
import pickle
import sys

import torch


def check_checkpoint(path):
    with torch.serialization.safe_globals([torch.nn.parameter.UninitializedParameter,
                                          torch.nn.parameter.UninitializedBuffer]):
        payload = torch.load(path, map_location='cpu', weights_only=True)
    return payload['training_state']['optimizer_step']


def main():
    for root in map(Path, sys.argv[1:]):
        for arm in sorted(p for p in root.iterdir() if p.is_dir() and p.name != 'matching'):
            latest = json.loads((arm / 'latest.json').read_text()) if (arm / 'latest.json').exists() else None
            print(f'== {root.parent.parent.name}/{arm.name} latest.json -> {latest}', flush=True)
            for path in sorted(arm.glob('*.pth')):
                try:
                    step = check_checkpoint(path)
                    print(f'OK   {path.name} step={step} bytes={path.stat().st_size}', flush=True)
                except Exception as error:  # noqa: BLE001 - report every failure mode
                    print(f'BAD  {path.name} bytes={path.stat().st_size} {type(error).__name__}: {str(error)[:80]}', flush=True)
            for folder in sorted((arm / 'evaluations').glob('step_*')):
                problems = []
                try:
                    metrics = json.loads((folder / 'metrics.json').read_text())
                    assert metrics['optimizer_step'] == int(folder.name.split('_')[1].split('-')[0])
                except Exception as error:  # noqa: BLE001
                    problems.append(f'metrics {type(error).__name__}')
                try:
                    with lzma.open(folder / 'generated_graphs.pickle.xz') as handle:
                        count = len(pickle.load(handle))
                except Exception as error:  # noqa: BLE001
                    problems.append(f'graphs {type(error).__name__}')
                    count = 0
                print(f"{'OK  ' if not problems else 'BAD '} eval {folder.name} graphs={count} {' '.join(problems)}", flush=True)
            rows, bad = 0, 0
            for line in (arm / 'history.jsonl').read_text().splitlines():
                try:
                    json.loads(line)
                    rows += 1
                except json.JSONDecodeError:
                    bad += 1
            print(f'history rows={rows} unreadable={bad}', flush=True)


if __name__ == '__main__':
    main()
