"""Check a physical SBM batch on large training graphs; never alters snapshots."""

import argparse
import json
import pickle
from pathlib import Path
import time

import torch
import yaml

from higen_runner import HiGeN_Runner
from model_higen import Graph_Gen_MultiLevels
from utils.arg_helper import get_config
from utils.higen_data import HigenData
from utils.train_helper import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=20)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    raw = yaml.safe_load(Path('configs/paper_candidate_SBM_higen.yaml').read_text())
    raw['train']['batch_size'] = args.batch_size
    path = args.output/'config.yaml'
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    config = get_config(str(path), exp_dir=str(args.output/'runtime'), gpu=0)
    config.use_amp = False
    config.verbose = 0
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(1234)
    runner = HiGeN_Runner(config)
    sizes = []
    for file in runner.file_names_train:
        with open(file, 'rb') as handle:
            sizes.append((pickle.load(handle)[0].leaf_graph().num_nodes, file))
    largest = sorted(sizes, reverse=True)[:args.batch_size]
    dataset = HigenData(config, [file for _,file in largest], len(largest), tag='train')
    model = Graph_Gen_MultiLevels(config).to(config.device)
    load_model(model, 'exp/sbm-higen-fresh-20261106/models/SBM/-/model_snapshot_0001000.pth', config.device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.train.lr)
    torch.cuda.reset_peak_memory_stats()
    result = {'batch_size':args.batch_size,'width':128,'amp':False,
              'graph_nodes':[int(n) for n,_ in largest], 'device':torch.cuda.get_device_name(),
              'total_memory_bytes':torch.cuda.get_device_properties(0).total_memory}
    start = time.perf_counter()
    stage = 'collation'
    try:
        batch = dataset.collate_fn([dataset[index] for index in range(len(dataset))])
        stage = 'transfer'
        batch = dataset.to_device(batch, config.device)
        stage = 'forward'
        loss = model(batch)
        assert torch.isfinite(loss)
        stage = 'backward'
        loss.backward()
        stage = 'optimizer'
        optimizer.step()
        torch.cuda.synchronize()
        result.update(fits=True, loss=float(loss))
    except torch.cuda.OutOfMemoryError as error:
        result.update(fits=False, failure_stage=stage, error=str(error).split('\n')[0])
    result.update(seconds=time.perf_counter()-start,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved())
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result), flush=True)
    runner.writer.close()


if __name__ == '__main__':
    main()
