"""One allocation, three concurrent backbone arms on one GPU; source verification and peer-failure stop.

Run from the deployed source root; the manifest is written by prepare_deployment.py. Adapted from
scripts/agent/exp/fidelity-flags-20261116/launch_all.py.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument('--data', default='/home/zhuraa/projects/GDL-HiGen/data/scaling-v1/small')
parser.add_argument('--group', default='sbm-backbone-ablation-seed1234-20261117')
parser.add_argument('--expected-split', nargs=3, default=['128', '32', '40'])
parser.add_argument('--split-name', default='local-disjoint-seed1234')
parser.add_argument('--validation-overlaps-train', action='store_true')
parser.add_argument('--run-prefix', default='backbone')
parser.add_argument('--data-manifest', help='manifest.json of the data collection; every listed file hash is verified')
parser.add_argument('--arms', nargs='+', default=['graphgps', 'grit', 'gatedgcnplus'])
parser.add_argument('--reference-matching', help='matching/ folder of an earlier job to compare data streams with')
parser.add_argument('--steps', type=int, default=96000, help='optimizer steps (a multiple of 3,200)')
parser.add_argument('--complete-name', default='complete.json',
                    help='group completion marker; distinct names let several groups share results/')
options = parser.parse_args()
DATA = options.data
STEPS = options.steps
assert STEPS % 3200 == 0 and 0 < STEPS <= 96000, STEPS
ARMS = options.arms
SCRIPT = 'scripts/agent/exp/backbone-ablation/run_backbone.py'

root = Path.cwd()
manifest = json.loads((root / 'scripts/agent/exp/backbone-ablation/deployment_manifest.json').read_text())
for name, expected in manifest['files'].items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name
import torch
import wandb
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
assert wandb.Api(timeout=30).project(os.environ['WANDB_PROJECT'], entity=os.environ['WANDB_ENTITY']).name == os.environ['WANDB_PROJECT']
if options.data_manifest:
    data_manifest = json.loads(Path(options.data_manifest).read_text())
    for name, entry in data_manifest['files'].items():
        assert hashlib.sha256((Path(DATA) / name).read_bytes()).hexdigest() == entry['sha256'], name
    print('DATA_VERIFIED', len(data_manifest['files']), data_manifest['sizes'], flush=True)
print('SOURCE_AND_WANDB_VERIFIED', torch.cuda.get_device_name(), len(manifest['files']), flush=True)
output = root / 'results'
output.mkdir(exist_ok=True)
if (output / options.complete_name).exists():
    print('ALREADY_COMPLETE', flush=True)
    sys.exit(0)
processes, handles = {}, []


def stop(*_):
    for process in processes.values():
        if process.poll() is None:
            process.terminate()


signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
try:
    for arm in ARMS:
        handle = (output / f'{arm}.log').open('a')
        handles.append(handle)
        processes[arm] = subprocess.Popen(
            [sys.executable, '-u', SCRIPT, '--arm', arm, '--output', str(output), '--data', DATA,
             '--steps', str(STEPS), '--group', options.group, '--expected-split', *options.expected_split,
             '--split-name', options.split_name, '--run-prefix', options.run_prefix, '--peers', *ARMS]
            + (['--reference-matching', options.reference_matching] if options.reference_matching else [])
            + (['--validation-overlaps-train'] if options.validation_overlaps_train else []), stdout=handle, stderr=subprocess.STDOUT)
    while any(p.poll() is None for p in processes.values()):
        failures = {a: p.returncode for a, p in processes.items() if p.poll() not in (None, 0)}
        if failures:
            stop()
            raise RuntimeError(f'Peer failure; saved checkpoints retained: {failures}')
        time.sleep(2)
    assert all(p.returncode == 0 for p in processes.values())
    (output / options.complete_name).write_text(json.dumps({'steps': STEPS, 'arms': ARMS, 'split': options.split_name}))
    print('BACKBONE_ABLATION_COMPLETE', flush=True)
finally:
    stop()
    for process in processes.values():
        try:
            process.wait(timeout=90)
        except subprocess.TimeoutExpired:
            process.kill()
    for handle in handles:
        handle.close()
