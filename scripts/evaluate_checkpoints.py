"""Select a checkpoint using validation MMD, then evaluate it once on test graphs."""
import argparse, json, lzma, os, pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
np.float = float
import torch
import yaml
from utils.arg_helper import get_config
from utils.logger import setup_logging
from utils.eval_helper import degree_stats, clustering_stats, spectral_stats, orbit_stats_all
from higen_runner import HiGeN_Runner
from evaluation_audit import audit_splits, audit_generated, evaluation_settings, score_graphs

p = argparse.ArgumentParser()
p.add_argument('--config', default='configs/higen_Enz_paper.yaml')
p.add_argument('--model-dir', required=True)
p.add_argument('--epochs', required=True, help='Comma-separated saved epochs to compare')
p.add_argument('--seeds', default='1234,1235,1236')
p.add_argument('--output', required=True, help='New output directory for results')
p.add_argument('--compare-audit', help='Prior audit.json to check evaluation settings and split identity')
a = p.parse_args()
out = Path(a.output).resolve()
if out.exists():
    raise SystemExit(f'{out} already exists; choose a new output directory')
out.mkdir(parents=True)
with open(a.config) as f:
    eval_config = yaml.safe_load(f)
if eval_config['dataset']['is_overwrite_precompute']:
    raise SystemExit('Evaluation requires precomputed, disjoint splits; disable is_overwrite_precompute')
cache_root = Path(eval_config['dataset']['data_path']) / eval_config['dataset']['name']
for split_name in ('train', 'dev', 'test'):
    folder = cache_root / f"{eval_config['model']['name']}_{split_name}_{eval_config['dataset']['node_order']}_precompute"
    if not folder.is_dir() or not any(folder.glob('*.p')):
        raise SystemExit(f'Missing or empty cache: {folder}')
eval_config['test']['test_model_dir'] = str(out)
config_path = out / 'input_config.yaml'
config_path.write_text(yaml.safe_dump(eval_config))
epochs = [int(x) for x in a.epochs.split(',')]
seeds = [int(x) for x in a.seeds.split(',')]
if not epochs or not seeds:
    raise SystemExit('At least one epoch and seed are required')
model_dir = str(Path(a.model_dir).resolve())
for epoch in epochs:
    if not (Path(model_dir) / f'model_snapshot_{epoch:07}.pth').is_file():
        raise SystemExit(f'Missing checkpoint {epoch}')
torch.set_num_threads(4)
setup_logging('INFO', str(out / 'evaluation.log'))
audit = {'settings': evaluation_settings(eval_config), 'split': None, 'runs': []}
audit_path = out / 'audit.json'
def save_audit():
    audit_path.write_text(json.dumps(audit, indent=2))
save_audit()
if a.compare_audit:
    previous = json.loads(Path(a.compare_audit).read_text())
    if previous['settings'] != audit['settings']:
        raise ValueError('Evaluation settings differ from comparison audit; inspect audit.json files')

results = {'epochs': epochs, 'seeds': seeds, 'kernel': 'gaussian_tv', 'selection': 'minimum mean of the four validation MMD scores, averaged over generation seeds', 'validation': {}}
test_refs = None
for epoch in epochs:
    runs = []
    for seed in seeds:
        config = get_config(str(config_path), is_test=True, tag=f'epoch_{epoch}_seed_{seed}', subdir='', gpu=-1, test_model_name=str(epoch))
        config.test.test_model_dir = model_dir
        config.train.is_resume = False
        config.test.is_vis = False
        config.use_amp = False
        np.random.seed(seed); torch.manual_seed(seed)
        runner = HiGeN_Runner(config)
        split = audit_splits({'train': runner.graphs_train, 'dev': runner.graphs_dev,
                              'test': runner.graphs_test},
                             Path(config.dataset.data_path) / config.dataset.name / 'split_manifest.json')
        if audit['split'] is not None and audit['split'] != split:
            raise ValueError('Split changed during evaluation')
        audit['split'] = split
        save_audit()
        if a.compare_audit and previous['split'] != split:
            raise ValueError('Split differs from comparison audit')
        dev = [g[0].to_networkx(level='leaf', add_node_parts=True, add_child_cluster=True) for g in runner.graphs_dev]
        test_refs = [g[0].to_networkx(level='leaf', add_node_parts=True, add_child_cluster=True) for g in runner.graphs_test]
        try:
            runner.test(save_graphs=True)
        except Exception as exc:
            audit['runs'].append({'phase': 'generation', 'epoch': epoch, 'seed': seed, 'error': repr(exc)})
            save_audit()
            raise
        finally:
            runner.writer.close()
        with lzma.open(os.path.join(config.save_dir, f'gen_graphs_epoch_{epoch:07}.pickle.xz'), 'rb') as f:
            generated, counts = audit_generated(pickle.load(f), config.test.num_test_gen)
        entry = {'phase': 'validation', 'epoch': epoch, 'seed': seed, 'generation': counts}
        audit['runs'].append(entry)
        save_audit()
        score, entry['orbit'] = score_graphs(dev, generated)
        save_audit()
        if counts['returned_records'] != counts['requested'] or counts['none_or_missing_leaf'] or counts['empty'] or entry['orbit']['failed'] or not all(np.isfinite(v) for v in score.values()):
            raise ValueError('Generation or orbit failures; see audit.json')
        if not all(np.isfinite(v) for v in score.values()):
            raise ValueError('Non-finite validation metric')
        runs.append({'seed': seed, 'scores': score})
        print('validation', epoch, seed, score, flush=True)
    results['validation'][str(epoch)] = runs
best = min(epochs, key=lambda e: np.mean([v for run in results['validation'][str(e)] for v in run['scores'].values()]))
results['selected_epoch'] = best
results['test'] = []
for seed in seeds:
    path = out / f'epoch_{best}_seed_{seed}' / f'gen_graphs_epoch_{best:07}.pickle.xz'
    with lzma.open(path, 'rb') as f:
        generated, counts = audit_generated(pickle.load(f), config.test.num_test_gen)
    entry = {'phase': 'test', 'epoch': best, 'seed': seed, 'generation': counts}
    audit['runs'].append(entry)
    save_audit()
    scores, entry['orbit'] = score_graphs(test_refs, generated)
    save_audit()
    if counts['returned_records'] != counts['requested'] or counts['none_or_missing_leaf'] or counts['empty'] or entry['orbit']['failed'] or not all(np.isfinite(v) for v in scores.values()):
        raise ValueError('Generation or orbit failures; see audit.json')
    results['test'].append({'seed': seed, 'scores': scores})
    print('test', best, seed, scores, flush=True)
(out / 'results.json').write_text(json.dumps(results, indent=2))
print('Selected epoch', best, 'results:', out / 'results.json')
