"""Bounded concurrency timing for the masked SBM candidates; no long trials."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def worker(args):
    import numpy as np
    import torch
    import yaml
    from higen_runner import HiGeN_Runner
    from model_higen import Graph_Gen_MultiLevels, HG
    from utils.arg_helper import get_config
    from utils.evaluate_metrics import evaluate
    from utils.train_helper import load_model
    from benchmark_sbm_evaluation import timed_objective
    import pickle

    args.output.mkdir(parents=True, exist_ok=False)
    raw = yaml.safe_load(Path('configs/paper_candidate_SBM_higen.yaml').read_text())
    for key in ('hidden_dim', 'embedding_dim', 'hidden_dim_gps'):
        raw['model'][key] = args.width
    raw['train'].update(max_epoch=2, batch_size=2, snapshot_epoch=2, wd=args.wd, is_resume=False)
    config_path = args.output/'training.yaml'
    config_path.write_text(yaml.safe_dump(raw, sort_keys=False))
    config = get_config(str(config_path), exp_dir=str(args.output/'models'), tag='timing', gpu=0)
    config.use_amp = False
    config.verbose = 0
    assert config.gt.layer_type == 'CustomGatedGCN+BiasedTransformer'
    assert config.gt.dim_hidden == config.gt.dim_inner == config.model.hidden_dim == args.width
    assert config.model.mask_bipart_attention and config.dataset.holdout_validation
    assert not config.dataset.is_overwrite_precompute
    torch.set_num_threads(2)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    np.random.seed(1234)
    torch.manual_seed(1234)
    runner = HiGeN_Runner(config)
    assert (runner.num_train, runner.num_dev, runner.num_test_gt) == (128, 32, 40)
    runner.stat_HG_pmf.compute_stat_of_degree(runner.graphs_train)
    result = {'width': args.width, 'weight_decay': args.wd, 'epochs': [],
              'batch_size': 2, 'seed': 1234, 'attention': config.gt.layer_type,
              'split_sizes': [128, 32, 40], 'model_dir': config.save_dir}

    class Timing:
        def log(self, values):
            torch.cuda.synchronize()
            result['epochs'].append({**values,
                'max_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
                'max_cuda_reserved_bytes': torch.cuda.max_memory_reserved()})
            save(args.output/'result.json', result)
            print(json.dumps(values), flush=True)
            torch.cuda.reset_peak_memory_stats()

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    runner.train(tracking=Timing())
    result['training_seconds'] = time.perf_counter()-start
    result['training_complete_unix'] = time.time()
    save(args.output/'result.json', result)
    if args.evaluate:
        # Release the training model before loading its snapshot: this exercises
        # three evaluation processes, not three training plus extra evaluators.
        torch.cuda.empty_cache()
        model = Graph_Gen_MultiLevels(config).to(config.device)
        load_model(model, Path(config.save_dir)/'model_snapshot_0000002.pth', config.device)
        model.eval()
        result['evaluation'] = {'note': 'Fresh epoch-2 weights; timing/resource diagnostic only.'}
        result['evaluation']['train_objective'] = timed_objective(config, model, runner.file_names_train, 'train')
        result['evaluation']['validation_objective'] = timed_objective(config, model, runner.file_names_dev, 'validation')
        with Path('data/paper_candidates/DEV_TEST/SBM/DEV_graphs_SBM.pickle').open('rb') as file:
            reference = pickle.load(file)
        np.random.seed(1234)
        torch.manual_seed(1234)
        roots = runner.stat_HG_pmf.sample2(32)
        torch.cuda.synchronize()
        start = time.perf_counter()
        graphs = []
        with torch.no_grad():
            for index, (levels, nodes, weight, edges) in enumerate(roots):
                root = HG.make_root_graph(num_leafnodes=nodes, sum_leafedges=weight,
                       num_leafedges=edges, n_levels=levels, hg_name=f'capacity-{index}').to(config.device)
                graph = model.generate([root])[0].to_networkx(level='all')[-1]
                assert len(graph)>0
                graphs.append(graph)
        torch.cuda.synchronize()
        scores = evaluate(reference, graphs, ('mmd_degree','mmd_clustering','mmd_4orbits','mmd_spectral'))
        result['evaluation']['generation_and_mmd_seconds'] = time.perf_counter()-start
        result['evaluation']['timing_only_scores'] = {key:float(value) for key,value in scores.items()}
        result['evaluation']['max_cuda_allocated_bytes'] = torch.cuda.max_memory_allocated()
        result['evaluation']['max_cuda_reserved_bytes'] = torch.cuda.max_memory_reserved()
        result['evaluation']['complete_unix'] = time.time()
    result['complete'] = True
    save(args.output/'result.json', result)


def gpu_sample():
    values = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu,power.draw',
                                     '--format=csv,noheader,nounits'], text=True).strip().split(',')
    return {'unix': time.time(), 'memory_mib': float(values[0]),
            'gpu_utilization_percent': float(values[1]), 'power_watts': float(values[2])}


def coordinator(args):
    args.output.mkdir(parents=True, exist_ok=False)
    cases = [('two_width128', [(128,0.),(128,1e-4)], False),
             ('three_planned', [(64,0.),(128,0.),(128,1e-4)], True)]
    overall = []
    for name, variants, evaluate in cases:
        output = args.output/name
        output.mkdir()
        workers, logs = [], []
        row = {'case': name, 'variants': variants, 'evaluate': evaluate, 'samples': []}
        start = time.perf_counter()
        try:
            for index, (width, wd) in enumerate(variants):
                directory = output/f'worker-{index}'
                log = (output/f'worker-{index}.log').open('w')
                logs.append(log)
                command = [sys.executable, '-u', __file__, 'worker', '--output', str(directory),
                           '--width', str(width), '--wd', str(wd)]
                if evaluate:
                    command.append('--evaluate')
                workers.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
            while any(process.poll() is None for process in workers):
                sample = gpu_sample()
                row['samples'].append(sample)
                if sample['memory_mib'] > 11750:
                    raise RuntimeError('Memory headroom fell below about 0.5 GiB; stopping this benchmark group')
                if any(process.poll() not in (None,0) for process in workers):
                    raise RuntimeError('A benchmark worker failed; see preserved logs')
                save(output/'capacity.json', row)
                time.sleep(1)
            if any(process.returncode != 0 for process in workers):
                raise RuntimeError('A benchmark worker failed; see preserved logs')
            row['results'] = [json.loads((output/f'worker-{index}/result.json').read_text())
                              for index in range(len(workers))]
            row['group_seconds'] = time.perf_counter()-start
            row['peak_gpu_memory_mib'] = max(sample['memory_mib'] for sample in row['samples'])
            row['mean_gpu_utilization_percent'] = sum(s['gpu_utilization_percent'] for s in row['samples'])/len(row['samples'])
            row['complete'] = True
        finally:
            for process in workers:
                if process.poll() is None:
                    process.terminate()
            for process in workers:
                process.wait()
            for log in logs:
                log.close()
            save(output/'capacity.json', row)
        overall.append(row)
        save(args.output/'results.json', overall)
        print(json.dumps({key:value for key,value in row.items() if key not in ('samples','results')}), flush=True)
    print('CONCURRENCY_CHECKS_COMPLETE', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('worker','coordinator'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--width', type=int, default=128)
    parser.add_argument('--wd', type=float, default=0)
    parser.add_argument('--evaluate', action='store_true')
    args = parser.parse_args()
    (worker if args.mode=='worker' else coordinator)(args)


if __name__ == '__main__':
    main()
