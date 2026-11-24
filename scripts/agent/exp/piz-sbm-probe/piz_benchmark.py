"""Measure the suite's training throughput at different worker counts."""

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

from run_sbm_suite import write_json


def measure_case(plan, output, workers, variant, steps, gpu):
    output.mkdir()
    specifications = {}
    for index in range(workers):
        name = f'{variant}-{index + 1}'
        specification = json.loads(Path(plan['jobs'][variant]).read_text())
        specification.update(output=str(output / name), phases=[{'id': variant, 'target_steps': steps}],
                             early_evaluation_steps=[], evaluate_every_steps=steps,
                             log_every_steps=steps // 4)
        path = output / f'{name}.json'
        write_json(path, specification)
        specifications[name] = str(path)

    plan_path = output / 'plan.json'
    write_json(plan_path, {**plan, 'queue': list(specifications), 'jobs': specifications,
                           'max_parallel': workers})
    command = [sys.executable, '-u', 'run_sbm_suite.py', 'launch', '--plan', str(plan_path)]
    gpu_query = ['nvidia-smi', '-i', gpu, '--query-gpu=memory.used,utilization.gpu',
                 '--format=csv,noheader,nounits']
    start = time.monotonic()
    peak_memory, utilizations, samples = 0, [], 0
    with (output / 'launcher.log').open('w') as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        while process.poll() is None:
            try:
                reading = subprocess.check_output(gpu_query, text=True, timeout=5).strip().split(',')
                peak_memory = max(peak_memory, int(reading[0]))
                utilizations.append(int(reading[1]))
                samples += 1
            except (OSError, subprocess.SubprocessError, ValueError):
                # NVML telemetry is optional. Worker logs remain the speed and completion evidence.
                pass
            time.sleep(2)
        code = process.wait()

    row = {'variant': variant, 'workers': workers, 'target_updates_per_worker': steps,
           'wall_seconds': time.monotonic() - start, 'exit_code': code,
           'peak_gpu_used_mib': peak_memory if samples else None,
           'mean_gpu_utilization_percent': statistics.mean(utilizations) if samples else None,
           'gpu_samples': samples, 'worker_results': []}
    for name in specifications:
        history = output / name / variant / 'history.jsonl'
        if not history.is_file():
            continue
        records = [json.loads(line) for line in history.read_text().splitlines()]
        timing = [r for r in records if 'timing/seconds_per_optimizer_update' in r]
        evaluated = [r for r in records if 'timing/evaluation_seconds' in r]
        row['worker_results'].append({
            'name': name,
            'complete': (output / name / 'complete.json').is_file(),
            'updates': timing[-1]['optimizer_step'] if timing else 0,
            'seconds_per_update_after_warmup': statistics.mean(
                r['timing/seconds_per_optimizer_update'] for r in timing[1:]) if len(timing) > 1 else None,
            'timing_windows': [[r['optimizer_step'], r['timing/seconds_per_optimizer_update']] for r in timing],
            'evaluation_seconds': [r['timing/evaluation_seconds'] for r in evaluated],
        })
    write_json(output / 'result.json', row)
    print(json.dumps(row), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--gpu', required=True, help='Single GPU index or UUID assigned by Slurm')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    assert plan['smoke'] and plan['dataset_verified']
    args.output.mkdir()
    rows = []
    for name, workers, variant, steps in (
        ('r1-solo', 1, 'R1', 128),
        ('r1-pair', 2, 'R1', 128),
        ('r1-triple', 3, 'R1', 128),
        ('r5-solo', 1, 'R5_R9', 128),
        ('r10-solo', 1, 'R10', 24),
    ):
        rows.append(measure_case(plan, args.output / name, workers, variant, steps, args.gpu))
        write_json(args.output / 'summary.json', rows)
        if rows[-1]['exit_code'] and workers == 1:
            break
    if any(row['exit_code'] for row in rows):
        raise SystemExit('A probe failed; results and worker logs are preserved.')


if __name__ == '__main__':
    main()
