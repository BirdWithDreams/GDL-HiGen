"""Time the existing width-128 evaluation procedure without changing weights."""

import time
PROCESS_START = time.perf_counter()

import argparse
import json
import pickle
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from investigate_sbm_plateau import RUN, METRICS, SEEDS, setup, save
from model_higen import Graph_Gen_MultiLevels, HG
from utils.higen_data import HigenData
from utils.train_helper import load_model
from utils.evaluate_metrics import evaluate


def timed_objective(config, model, files, split):
    np.random.seed(1234)
    torch.manual_seed(1234)
    dataset = HigenData(config, files, len(files), tag=split)
    loader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0,
                                         collate_fn=dataset.collate_fn)
    torch.cuda.synchronize()
    start = time.perf_counter()
    losses = []
    with torch.no_grad():
        for batch in loader:
            losses.append(float(model(dataset.to_device(batch, config.device))))
    torch.cuda.synchronize()
    return {'seconds': time.perf_counter()-start, 'graphs': len(files), 'objective': float(np.mean(losses))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--attention-mask', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config, runner = setup(args.output)
    if args.attention_mask:
        config.model.mask_bipart_attention = True
        config.gt.layer_type = config.gt.layer_type.rsplit('+', 1)[0] + '+BiasedTransformer'
        config.model.layer_type_gps = config.gt.layer_type
    model = Graph_Gen_MultiLevels(config).to(config.device)
    load_model(model, RUN/'models/SBM/-/model_snapshot_0001000.pth', config.device)
    model.eval()
    torch.cuda.synchronize()
    result = {'device': torch.cuda.get_device_name(), 'checkpoint': 1000,
              'mask_bipart_attention': config.model.get('mask_bipart_attention', False),
              'graphgps_layer_type': config.gt.layer_type,
              'setup_including_imports_seconds': time.perf_counter()-PROCESS_START}
    result['validation_objective'] = timed_objective(config, model, runner.file_names_dev, 'validation')
    result['train_objective'] = timed_objective(config, model, runner.file_names_train, 'train')
    with Path('data/paper_candidates/DEV_TEST/SBM/DEV_graphs_SBM.pickle').open('rb') as file:
        reference = pickle.load(file)
    replicates = []
    for seed in SEEDS:
        np.random.seed(seed)
        torch.manual_seed(seed)
        root_stats = runner.stat_HG_pmf.sample2(32)
        roots = [HG.make_root_graph(num_leafnodes=n, sum_leafedges=w, num_leafedges=m,
                 n_levels=l, hg_name=f'timing-{index}').to(config.device)
                 for index, (l,n,w,m) in enumerate(root_stats)]
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            generated = [model.generate([root])[0] for root in roots]
        torch.cuda.synchronize()
        generation_time = time.perf_counter()-start
        start = time.perf_counter()
        graphs = [hierarchy.to_networkx(level='all')[-1] for hierarchy in generated]
        conversion_time = time.perf_counter()-start
        metric_times = {}
        scores = {}
        for metric in METRICS:
            start = time.perf_counter()
            scores.update(evaluate(reference, graphs, [metric]))
            metric_times[metric] = time.perf_counter()-start
        row = {'seed': seed, 'graphs': 32, 'generation_seconds': generation_time,
               'conversion_seconds': conversion_time, 'metric_seconds': metric_times,
               'scores': {key:float(value) for key,value in scores.items()}}
        row['total_seconds'] = generation_time+conversion_time+sum(metric_times.values())
        replicates.append(row)
        result['replicates'] = replicates
        save(args.output/'timing.json', result)
        print(json.dumps(row), flush=True)
    result['one_seed_evaluation_seconds'] = result['validation_objective']['seconds']+float(np.mean([row['total_seconds'] for row in replicates]))
    result['three_seed_evaluation_seconds'] = result['validation_objective']['seconds']+sum(row['total_seconds'] for row in replicates)
    result['three_seed_with_train_reevaluation_seconds'] = result['three_seed_evaluation_seconds']+result['train_objective']['seconds']
    result['total_process_seconds'] = time.perf_counter()-PROCESS_START
    log = RUN.with_name(RUN.name+'-error.log').read_text(errors='replace')
    epochs = [(int(epoch), datetime.strptime(stamp, '%Y-%m-%d %H:%M:%S,%f'))
              for stamp, epoch in re.findall(r'(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}).*?\*{5,} NLL Loss @ epoch (\d+)=', log)]
    durations = [(epoch, (stamp-previous_stamp).total_seconds())
                 for (previous_epoch, previous_stamp), (epoch, stamp) in zip(epochs, epochs[1:])
                 if epoch == previous_epoch+1]
    result['recorded_training_epoch_seconds'] = {
        'median': float(np.median([duration for _,duration in durations])),
        'mean': float(np.mean([duration for _,duration in durations])),
        'first_1000_mean': float(np.mean([duration for epoch,duration in durations if epoch<=1000])),
        'p95': float(np.quantile([duration for _,duration in durations],.95)),
    }
    save(args.output/'timing.json', result)
    print(json.dumps(result), flush=True)
    runner.writer.close()


if __name__ == '__main__':
    main()
