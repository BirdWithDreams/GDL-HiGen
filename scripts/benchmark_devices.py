#!/usr/bin/env python3
"""Benchmark complete training steps, including batch loading and device transfer."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from higen_runner import HiGeN_Runner
from model_higen import Graph_Gen_MultiLevels
from utils.arg_helper import get_config
from utils.higen_data import HigenData


def sync(device):
    if device == 'mps':
        torch.mps.synchronize()


def run(args, device, repeat):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device == 'mps':
        torch.mps.manual_seed(args.seed)
    start = time.perf_counter()
    config = get_config(args.config, exp_dir='exp/benchmark', tag=f'{device}-{repeat}', gpu=0)
    config.device = device
    config.use_gpu = device == 'mps'
    config.use_amp = False
    config.seed = args.seed
    config.verbose = 0
    config.train.num_workers = 0
    runner = HiGeN_Runner(config)
    dataset = HigenData(config, file_names=runner.file_names_train, num_graphs=runner.num_train, tag='train')
    loader = torch.utils.data.DataLoader(dataset, batch_size=config.train.batch_size,
        shuffle=config.train.shuffle, num_workers=0, collate_fn=dataset.collate_fn, drop_last=False)
    if len(loader) == 0:
        raise RuntimeError('Training loader is empty')
    model = Graph_Gen_MultiLevels(config).to(device)
    model.train()
    if config.train.optimizer == 'Adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=config.train.lr, weight_decay=config.train.wd)
    elif config.train.optimizer == 'SGD':
        optimizer = torch.optim.SGD(model.parameters(), lr=config.train.lr,
                                    momentum=config.train.momentum, weight_decay=config.train.wd)
    else:
        raise ValueError(f'Unsupported optimizer: {config.train.optimizer}')
    sync(device)
    setup = time.perf_counter() - start
    iterator = iter(loader)
    timings, losses = [], []
    for step in range(args.warmup + args.steps):
        sync(device)
        start = time.perf_counter()
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        batch = dataset.to_device(batch, device=device)
        optimizer.zero_grad()
        loss = model(batch)
        loss.backward()
        optimizer.step()
        sync(device)
        elapsed = time.perf_counter() - start
        value = loss.detach().item()
        if not np.isfinite(value):
            raise RuntimeError(f'Non-finite loss at step {step}: {value}')
        if step >= args.warmup:
            timings.append(elapsed)
            losses.append(value)
    runner.writer.close()
    return {'device': device, 'repeat': repeat + 1, 'setup_seconds': setup,
            'step_seconds': timings, 'mean_step_seconds': statistics.mean(timings),
            'losses': losses}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/higen_smoke_mps.yaml')
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--steps', type=int, default=4)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--output', default='exp/benchmark/results.json')
    args = parser.parse_args()
    if args.warmup < 0 or args.steps < 1 or args.repeats < 1:
        parser.error('warmup must be nonnegative; steps and repeats must be positive')
    if not torch.backends.mps.is_available():
        parser.error('MPS is unavailable; run on an MPS-enabled Mac with GPU access')
    results = []
    log_path = Path(args.output).with_suffix('.log')
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        for repeat in range(args.repeats):
            for device in (('cpu', 'mps') if repeat % 2 == 0 else ('mps', 'cpu')):
                print(f'Running {device} repeat {repeat + 1}/{args.repeats}', file=sys.__stderr__, flush=True)
                results.append(run(args, device, repeat))
    medians = {d: statistics.median(r['mean_step_seconds'] for r in results if r['device'] == d)
               for d in ('cpu', 'mps')}
    report = {'config': args.config, 'warmup_steps': args.warmup, 'measured_steps': args.steps,
              'repeats': args.repeats, 'seed': args.seed, 'torch_version': torch.__version__,
              'mps_fallback': os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0'),
              'median_mean_step_seconds': medians, 'cpu_over_mps': medians['cpu'] / medians['mps'],
              'runs': results}
    Path(args.output).write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    print(f'Log: {log_path}', file=sys.stderr)


if __name__ == '__main__':
    main()
