"""Run a small CPU load, forward/backward and generation block-order diagnostic."""
import argparse
import hashlib
import json
import pickle
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import yaml
from higen_runner import HiGeN_Runner
from model_higen import Graph_Gen_MultiLevels
from utils.arg_helper import get_config
from utils.graph_helper import HG
from utils.higen_data import HigenData


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', default='data/confirmatory_split/enzyme')
    p.add_argument('--block', default='data/confirmatory_block_5678/enzyme')
    p.add_argument('--config', default='data/confirmatory_block_5678/config.yaml')
    p.add_argument('--output', required=True)
    p.add_argument('--seed', type=int, default=1234)
    args = p.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    cfg = yaml.safe_load(Path(args.config).read_text())
    cfg['model']['is_connected_graph'] = False
    cfg['dataset']['data_path'] = str(Path(args.block).resolve().parent) + '/'
    cfg['train']['is_resume'] = False
    cfg['test']['is_vis'] = False
    cfg['seed'] = args.seed
    cfg_file = output / 'input.yaml'
    cfg_file.write_text(yaml.safe_dump(cfg, sort_keys=False))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    config = get_config(str(cfg_file), exp_dir=str(output / 'run'), tag='diagnostic', gpu=-1)
    config.use_amp = False
    config.train.num_workers = 0
    config.dataset.num_subgraph_batch = 100000
    report = {'status': 'running', 'seed': args.seed, 'permutation_seed': 5678,
              'scope': 'single diagnostic training step and one generated graph; not a quality evaluation'}
    report_path = output / 'report.json'
    def save():
        report_path.write_text(json.dumps(report, indent=2) + '\n')
    save()
    runner = None
    try:
        runner = HiGeN_Runner(config)
        selected = None
        folder = 'model_higen_train_BFSDC_precompute'
        for path in sorted((Path(args.block) / folder).glob('*.p')):
            base = Path(args.baseline) / folder / path.name
            with path.open('rb') as f:
                block_graph = pickle.load(f)[0]
            with base.open('rb') as f:
                base_graph = pickle.load(f)[0]
            if block_graph[-2] is not None and not torch.equal(block_graph[-2].adj(True), base_graph[-2].adj(True)):
                selected = (base, path, str(block_graph[-1].id))
                break
        if selected is None:
            raise RuntimeError('No changed parent target found')
        base_file, block_file, gid = selected
        base_item = HigenData(config, [str(base_file)], 1, tag='train')[0]
        block_dataset = HigenData(config, [str(block_file)], 1, tag='train')
        block_item = block_dataset[0]
        def signature(item):
            return [{'self': float(s.self_weight), 'labels': s.label.tolist()} for s in item[0][0]]
        before, after = signature(base_item), signature(block_item)
        if before == after:
            raise AssertionError('Normal loader parent targets did not change')
        report['loader'] = {'graph_id': gid, 'baseline_file': str(base_file.resolve()),
                            'block_file': str(block_file.resolve()), 'baseline_parent_targets': before,
                            'block_parent_targets': after, 'level_sample_counts': [[len(x[0]), len(x[1])] for x in block_item]}
        model = Graph_Gen_MultiLevels(config).to('cpu')
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=config.train.lr, weight_decay=config.train.wd)
        batch = block_dataset.to_device(block_dataset.collate_fn([block_item]), device='cpu')
        optimizer.zero_grad()
        loss = model(batch)
        if not bool(torch.isfinite(loss).all()):
            raise AssertionError('Nonfinite loss')
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not grads or not all(bool(torch.isfinite(g).all()) for g in grads):
            raise AssertionError('Nonfinite or absent gradients')
        optimizer.step()
        checkpoint = output / 'diagnostic_checkpoint.pth'
        torch.save(model.state_dict(), checkpoint)
        restored = Graph_Gen_MultiLevels(config).to('cpu')
        with torch.serialization.safe_globals([torch.nn.parameter.UninitializedParameter,
                                                torch.nn.parameter.UninitializedBuffer]):
            restored.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        restored.eval()
        stats = runner.stat_HG_pmf.sample2(n_sample=1, leaf_edge_weight=1)
        generated = []
        with torch.no_grad():
            for levels, nodes, edges, num_edges in stats:
                root = HG.make_root_graph(n_levels=levels, num_leafnodes=nodes,
                                          sum_leafedges=edges, num_leafedges=num_edges, hg_name='block_check')
                generated.extend(restored.generate([root]))
        if len(generated) != 1 or generated[0][-1] is None or generated[0][-1].num_nodes == 0:
            raise AssertionError('Generation did not produce one nonempty graph')
        if any(not bool(torch.isfinite(level.edge_weight).all()) for level in generated[0] if level is not None):
            raise AssertionError('Nonfinite generated edge weights')
        with (output / 'generated.pickle').open('wb') as f:
            pickle.dump(generated, f)
        report.update({'status': 'passed', 'loss': float(loss.detach()), 'parameters_with_gradients': len(grads),
                       'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                       'generated_graphs': len(generated), 'generated_leaf_nodes': generated[0][-1].num_nodes})
        save()
        print(f'Diagnostic passed: {report_path}', flush=True)
    except Exception as exc:
        report.update({'status': 'failed', 'error': repr(exc)})
        save()
        raise
    finally:
        if runner is not None:
            runner.writer.close()


if __name__ == '__main__':
    main()
