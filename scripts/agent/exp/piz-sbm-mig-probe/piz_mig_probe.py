"""Check the required HiGen workers together on one allocated MIG slice."""

import ctypes
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path.cwd()))
from run_sbm_suite import write_json


class Memory(ctypes.Structure):
    _fields_ = [(key, ctypes.c_ulonglong) for key in ('total', 'free', 'used')]


def memory_reader(uuid):
    try:
        lib = ctypes.CDLL('libnvidia-ml.so.1')
        handle = ctypes.c_void_p()
        if lib.nvmlInit_v2() != 0:
            return None
        for candidate in (uuid, f'MIG-{uuid}'):
            if lib.nvmlDeviceGetHandleByUUID(candidate.encode(), ctypes.byref(handle)) == 0:
                break
        else:
            return None
        is_mig = ctypes.c_uint()
        if lib.nvmlDeviceIsMigDeviceHandle(handle, ctypes.byref(is_mig)) != 0 or not is_mig.value:
            return None
    except (OSError, AttributeError):
        return None

    def read():
        memory = Memory()
        if lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(memory)) == 0:
            return memory.used

    return read


def measure_case(plan, output, variants, read_memory):
    output.mkdir()
    specs = {}
    for variant in variants:
        spec = json.loads(Path(plan['jobs'][variant]).read_text())
        steps = 8 if variant == 'R10' else 64
        phases = ([{'id': 'R5', 'target_steps': 32}, {'id': 'R9', 'target_steps': 64}]
                  if variant == 'R5_R9' else [{'id': variant, 'target_steps': steps}])
        spec.update(output=str(output / variant), phases=phases, early_evaluation_steps=[],
                    evaluate_every_steps=steps, log_every_steps=steps // 4)
        path = output / f'{variant}.json'
        write_json(path, spec)
        specs[variant] = str(path)

    plan_path = output / 'plan.json'
    write_json(plan_path, {**plan, 'queue': variants, 'jobs': specs, 'max_parallel': len(variants)})
    command = [sys.executable, '-u', 'run_sbm_suite.py', 'launch', '--plan', str(plan_path)]
    start = time.monotonic()
    memory = []
    print(f'Starting {output.name}: {", ".join(variants)}', flush=True)
    with (output / 'launcher.log').open('w') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        while process.poll() is None:
            used = read_memory() if read_memory else None
            if used is not None:
                memory.append(used)
            time.sleep(1)
        code = process.wait()

    row = {'case': output.name, 'wall_seconds': time.monotonic() - start,
           'exit_code': code, 'peak_gpu_bytes': max(memory, default=None),
           'gpu_samples': len(memory), 'workers': []}
    for variant, spec_path in specs.items():
        spec = json.loads(Path(spec_path).read_text())
        timing = []
        for phase in spec['phases']:
            history = output / variant / phase['id'] / 'history.jsonl'
            if history.is_file():
                timing.extend(record for record in map(json.loads, history.read_text().splitlines())
                              if 'timing/seconds_per_optimizer_update' in record)
        complete = (output / variant / 'complete.json').is_file()
        row['workers'].append({
            'variant': variant, 'phases': [phase['id'] for phase in spec['phases']],
            'complete': complete,
            'updates': timing[-1]['optimizer_step'] if timing else 0,
            'source_graphs': timing[-1]['progress/source_graphs'] if timing else 0,
            'seconds_per_update_after_warmup': statistics.mean(
                r['timing/seconds_per_optimizer_update'] for r in timing[1:]) if len(timing) > 1 else None,
        })
        if not complete:
            worker_log = output / f'{variant}-process.log'
            if worker_log.is_file():
                row['workers'][-1]['log_tail'] = worker_log.read_text().splitlines()[-10:]
    write_json(output / 'result.json', row)
    print(json.dumps(row), flush=True)
    return row


def main():
    check = """import json
import torch
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
device = torch.cuda.get_device_properties(0)
assert 20 * 1024**3 < device.total_memory < 30 * 1024**3, device
torch.ones(1, device='cuda').item()
print(json.dumps({'device': device.name, 'uuid': str(device.uuid),
                  'device_memory_bytes': device.total_memory}))
"""
    device = json.loads(subprocess.check_output([sys.executable, '-c', check], text=True))
    device['job'] = os.environ['SLURM_JOB_ID']
    output = Path(sys.argv[1])
    write_json(output / 'device.json', device)
    print(json.dumps(device), flush=True)
    read_memory = memory_reader(device['uuid'])
    plan = json.loads(Path('exp/piz/73590/prepared/plan.json').read_text())
    assert plan['smoke'] and plan['dataset_verified']
    variants = ['R5_R9', 'R10', 'R1', 'R2']
    rows = []
    for count in range(1, len(variants) + 1):
        row = measure_case(plan, output / f'workers-{count}', variants[:count], read_memory)
        rows.append(row)
        write_json(output / 'summary.json', rows)
        if row['exit_code'] or not all(worker['complete'] for worker in row['workers']):
            raise SystemExit('A worker failed. Completed cases and worker logs are preserved.')


if __name__ == '__main__':
    main()
