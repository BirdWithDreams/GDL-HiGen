"""Audit saved generation files without generating graphs or modifying original results."""
import argparse
import json
import lzma
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
np.float = float
import yaml
from evaluation_audit import audit_generated, audit_splits, evaluation_settings, score_graphs

p = argparse.ArgumentParser()
p.add_argument('--results-dir', required=True)
p.add_argument('--output', required=True, help='New audit JSON file')
p.add_argument('--epoch', type=int, help='Saved epoch to score (default: selected epoch)')
a = p.parse_args()
output = Path(a.output)
if output.exists():
    raise SystemExit('Output already exists')
results_dir = Path(a.results_dir)
config = yaml.safe_load((results_dir / 'input_config.yaml').read_text())
previous = json.loads((results_dir / 'results.json').read_text())
original_audit = json.loads((results_dir / 'audit.json').read_text())
epoch = a.epoch if a.epoch is not None else previous['selected_epoch']
if str(epoch) not in previous['validation']:
    raise SystemExit(f'Epoch {epoch} is not in the saved validation results')
root = Path(config['dataset']['data_path']) / config['dataset']['name']
splits = {}
for split in ('train', 'dev', 'test'):
    folder = root / f"{config['model']['name']}_{split}_{config['dataset']['node_order']}_precompute"
    splits[split] = []
    for path in sorted(folder.glob('*.p')):
        with path.open('rb') as f:
            splits[split].append(pickle.load(f))
report = {'settings': evaluation_settings(config), 'split': audit_splits(splits, root / 'split_manifest.json'),
          'runs': [], 'scope': 'Saved graphs only; original generation exceptions cannot be recovered.'}
if report['settings'] != original_audit['settings'] or report['split'] != original_audit['split']:
    raise SystemExit('Current settings or split differ from the original evaluation audit')
def save():
    output.write_text(json.dumps(report, indent=2))
save()
refs = {split: [g[0].to_networkx(level='leaf', add_node_parts=True, add_child_cluster=True)
                for g in splits[split]] for split in ('dev', 'test')}
for item in previous['validation'][str(epoch)]:
    seed = item['seed']
    path = results_dir / f'epoch_{epoch}_seed_{seed}' / f'gen_graphs_epoch_{epoch:07}.pickle.xz'
    with lzma.open(path, 'rb') as f:
        generated, counts = audit_generated(pickle.load(f), config['test']['num_test_gen'])
    if counts['returned_records'] != counts['requested'] or counts['none_or_missing_leaf'] or counts['empty']:
        raise ValueError(f'Invalid generated graph counts for seed {seed}: {counts}')
    for split, phase in [('dev', 'validation'), ('test', 'test')]:
        entry = {'phase': phase, 'epoch': epoch, 'seed': seed, 'generation': counts}
        report['runs'].append(entry)
        save()
        scores, entry['orbit'] = score_graphs(refs[split], generated)
        entry['scores'] = scores
        if entry['orbit']['failed'] or not all(np.isfinite(v) for v in scores.values()):
            raise ValueError('ORCA failures or non-finite scores')
        old = item['scores'] if phase == 'validation' else next((x['scores'] for x in previous['test'] if x['seed'] == seed), None) if epoch == previous['selected_epoch'] else None
        if old is not None:
            entry['max_abs_score_difference'] = max(abs(scores[k] - old[k]) for k in scores)
        save()
        if old is not None and entry['max_abs_score_difference'] > 1e-8:
            raise ValueError('Recalculated scores differ from the saved evaluation')
        print(phase, seed, scores, 'difference:', entry.get('max_abs_score_difference'), 'ORCA failures:', entry['orbit']['failed'], flush=True)
print('Audit:', output)
