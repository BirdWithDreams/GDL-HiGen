"""Run the verified partial-ordering arms on CPU, with restart by model."""
import argparse
import fcntl
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import sys

import yaml

from experiments.community_block_resume import completed_training, finished_evaluation, next_directory, run_command
from experiments.global_ordering.run_study import EPOCHS, METRICS, SEEDS, reference_path, source_files
from experiments.partial_ordering.prepare import BASE, GLOBAL, INTERMEDIATE, digest, identity, inventory, write_json
from experiments.partial_ordering.ordering import METHOD, PERMUTATION_SEED, STRENGTHS

ROOT = Path(__file__).resolve().parents[2]
BASELINE = Path('exp/community_block_study_20261117')
GLOBAL_STUDY = Path('exp/global_ordering_study_20261117')
INPUTS = Path('exp/partial_ordering_inputs_20261120')
ORCHESTRATOR = 'scripts/run_community_block_study.py'
SEED_LIST = ','.join(map(str, SEEDS))
EPOCH_LIST = ','.join(map(str, EPOCHS))


def load(path):
    return json.loads(path.read_text())


def matching_config(path):
    config = yaml.safe_load(path.read_text())
    config.pop('seed', None)
    config.pop('exp_dir', None)
    del config['dataset']['data_path']
    return config


def checkpoint_hashes(run, seed):
    model = run / 'checkpoints/enzyme' / f'-seed_{seed}'
    return {str(epoch): digest(model / f'model_snapshot_{epoch:07}.pth') for epoch in EPOCHS}


def loader_order(run, cache):
    post_run = run / 'provenance/post_run'
    path = post_run / 'loaded_graph_order.json'
    record = load(path)
    if (record['device'] != 'cpu' or
            digest(path) != load(post_run / 'record.json')['loader_order_sha256']):
        raise ValueError(f'CPU and loader order could not be verified: {run}')
    return {split: [(str(Path(graph['file']).relative_to(cache.resolve())), graph['id'])
                    for graph in record['splits'][split]] for split in ('train', 'dev', 'test')}


def verify_training(run, seed, permutation, cache, expected_files, config, current_source, packages):
    provenance = run / 'provenance'
    record = load(provenance / 'record.json')
    if record['seed_roles'] != {'split': 1234, 'training': seed, 'permutation': permutation,
                               'augmentation': None, 'generation': None}:
        raise ValueError(f'Run seed roles differ: {run}')
    source = {k: v for k, v in record['source_files'].items() if k != ORCHESTRATOR}
    if (source != current_source or (provenance / 'packages.txt').read_text() != packages
            or record['python'] != sys.version or record['machine'] != platform.machine()
            or record['gpu_argument'] != -1):
        raise ValueError(f'Training source, package inventory, Python or CPU selection differs: {run}')
    if (digest(run / 'input.yaml') != record['input_config_sha256']
            or matching_config(run / 'input.yaml') != config
            or Path(record['cache_path']).resolve() != cache.resolve()
            or load(provenance / 'cache_inventory.json') != expected_files
            or record['cache_inventory_sha256'] != identity(expected_files)
            or not completed_training(run)):
        raise ValueError(f'Training config, cache or checkpoints differ: {run}')
    return record['platform']


def verify_evaluation(directory, reference=None):
    if not finished_evaluation(directory):
        raise ValueError(f'Incomplete evaluation: {directory}')
    audit = load(directory / 'audit.json')
    if reference is not None:
        previous = load(reference / 'audit.json')
        if any(audit[key] != previous[key] for key in ('settings', 'split')):
            raise ValueError(f'Evaluation settings or split differ: {directory}')
    results = load(directory / 'results.json')
    minimum = min(EPOCHS, key=lambda epoch: sum(row['scores'][metric]
                  for row in results['validation'][str(epoch)] for metric in METRICS))
    if results['selected_epoch'] != minimum or results['kernel'] != 'gaussian_tv':
        raise ValueError(f'Checkpoint selection or kernel differs: {directory}')


def preflight(inputs):
    prep = load(inputs / 'preparation.json')
    audit = load(inputs / 'split_audit.json')
    if (prep['method'] != METHOD or prep['strengths'] != list(STRENGTHS)
            or prep['seed'] != PERMUTATION_SEED or audit['split_seed'] != 1234
            or prep['graphs_checked_per_strength'] != 562):
        raise ValueError('Unexpected input protocol')
    for name, expected in prep['source_sha256'].items():
        if any(digest(path) != expected for path in (Path(__file__).with_name(name), inputs / 'preparation_source' / name)):
            raise ValueError(f'Preparation source differs: {name}')

    cache_files, config_paths = {}, {0: ROOT / 'configs/higen_Enz_confirmatory_bfsdc.yaml',
                                    100: ROOT / GLOBAL / 'config.yaml'}
    config = matching_config(config_paths[0])
    if (config['train']['max_epoch'] != 1000 or config['train']['snapshot_epoch'] != 200
            or config['train']['is_resume'] or config['model']['is_connected_graph']
            or config['dataset']['is_overwrite_precompute'] or config['model']['gen_completion'] != 'NumEdges_None'):
        raise ValueError('Training or generator configuration violates protocol')
    for p in STRENGTHS:
        label = f'p{p:03}'
        arm = inputs / label
        cache = {0: ROOT / BASE, 100: ROOT / GLOBAL / 'enzyme'}.get(p, arm / 'enzyme')
        split_hash = digest(cache / 'split_manifest.json')
        if split_hash != prep['split_manifest_sha256']:
            raise ValueError(f'Split manifest differs: {cache}')
        files = {**inventory(cache), 'split_manifest.json': split_hash}
        cache_files[p] = files
        cache_hash = identity({key: value for key, value in files.items() if key.endswith('.p')})
        if p in INTERMEDIATE:
            config_paths[p] = arm / 'config.yaml'
            diag = load(inputs / 'diagnostics' / label / 'report.json')
            perm_hash = digest(arm / 'permutations.json')
            audited = audit['arms'][label]
            expected = prep['arms'][str(p)]
            if (cache_hash != expected['cache_inventory_sha256'] or cache_hash != audited['cache_inventory_sha256']
                    or perm_hash != expected['permutation_manifest_sha256']
                    or perm_hash != audited['permutation_manifest_sha256']
                    or digest(config_paths[p]) != expected['config_sha256']
                    or audited['same_id_isomorphism_checks'] != 562 or audited['cross_split']['matches']
                    or audit['baseline']['cross_split']['matches'] or audited['manifest_sha256'] != split_hash
                    or diag['status'] != 'passed' or not Path(diag['loader']['block_file']).is_relative_to(cache)):
                raise ValueError(f'Cache, config, diagnostic or independent audit differs: {arm}')
        elif cache_hash != prep['base_inventory_sha256' if p == 0 else 'global_inventory_sha256']:
            raise ValueError(f'Endpoint cache differs: {cache}')
        configured = yaml.safe_load(config_paths[p].read_text())['dataset']['data_path']
        if (matching_config(config_paths[p]) != config or
                (ROOT / configured / 'enzyme').resolve() != cache.resolve()):
            raise ValueError(f'Configuration differs: {config_paths[p]}')
    if digest(GLOBAL / 'permutations.json') != prep['global_permutation_manifest_sha256']:
        raise ValueError('100% permutation record differs')

    baseline, global_study = ROOT / BASELINE, ROOT / GLOBAL_STUDY
    archived_global = load(global_study / 'study.json')
    if load(baseline / 'study.json')['status'] != 'completed' or archived_global['status'] != 'completed':
        raise ValueError('Both endpoint studies must be completed')
    global_commands = {run['name']: run['command'] for run in archived_global['runs']
                       if run['status'] == 'completed' and run['returncode'] == 0}
    current_source = {str(path.relative_to(ROOT)): digest(path) for path in source_files()
                      if str(path.relative_to(ROOT)) != ORCHESTRATOR}
    packages = ''.join(f'{item}\n' for item in sorted(
        f'{d.metadata.get("Name", "unknown")}=={d.version}' for d in importlib.metadata.distributions()))
    endpoints = {0: {}, 100: {}}
    for seed in SEEDS:
        reference = reference_path(baseline, 'evaluation', seed)
        for p, run, evaluation, permutation, cache in (
            (0, reference_path(baseline, 'training', seed), reference, None, ROOT / BASE),
            (100, global_study / f'train_global/seed_{seed}', global_study / f'eval_global_{seed}',
             PERMUTATION_SEED, ROOT / GLOBAL / 'enzyme'),
        ):
            os_version = verify_training(run, seed, permutation, cache, cache_files[p],
                                         config, current_source, packages)
            verify_evaluation(evaluation, reference)
            if p == 0:
                binding = load(evaluation / 'resume_evaluation_provenance.json')
                if binding != {'training_run': str(run), 'checkpoint_sha256': checkpoint_hashes(run, seed)}:
                    raise ValueError(f'BFSDC evaluation checkpoint binding differs: {evaluation}')
            else:
                command = global_commands[f'eval_global_{seed}']
                expected = {'--model-dir': run / 'checkpoints/enzyme' / f'-seed_{seed}',
                            '--output': evaluation, '--compare-audit': reference / 'audit.json'}
                if any(command[command.index(flag) + 1] != str(path) for flag, path in expected.items()):
                    raise ValueError(f'Global evaluation command differs: {evaluation}')
            endpoints[p][seed] = {'training': str(run), 'evaluation': str(evaluation), 'platform': os_version}
        if loader_order(Path(endpoints[0][seed]['training']), ROOT / BASE) != loader_order(
                Path(endpoints[100][seed]['training']), ROOT / GLOBAL / 'enzyme'):
            raise ValueError(f'Endpoint loader orders differ for seed {seed}')
    return prep, config_paths, cache_files, endpoints, current_source, packages


def run_model(directory, seed, config_path, cache_files, reference, current_source, packages):
    directory.mkdir(parents=True, exist_ok=True)
    attempts = sorted(directory.glob('train_*'))
    valid = [attempt / f'seed_{seed}' for attempt in attempts if completed_training(attempt / f'seed_{seed}')]
    if valid:
        run = valid[-1]
    else:
        attempt = next_directory(directory, 'train')
        run_command([sys.executable, str(ROOT / 'scripts/train_seeds.py'), '--config', str(config_path),
                     '--seeds', str(seed), '--permutation-seed', str(PERMUTATION_SEED),
                     '--output', str(attempt), '--gpu', '-1'], attempt.with_suffix('.log'))
        run = attempt / f'seed_{seed}'
    cache = config_path.parent / 'enzyme'
    os_version = verify_training(run, seed, PERMUTATION_SEED, cache,
                                 cache_files, matching_config(config_path), current_source, packages)
    if loader_order(run, cache) != loader_order(Path(reference['training']), ROOT / BASE):
        raise ValueError(f'Graph loader order differs from matched BFSDC model: {run}')
    reference = Path(reference['evaluation'])
    hashes = checkpoint_hashes(run, seed)
    binding = {'training': str(run), 'checkpoint_sha256': hashes, 'reference': str(reference)}
    for evaluation in sorted(directory.glob('eval_*/')):
        if (evaluation / 'checkpoint_binding.json').is_file() and load(evaluation / 'checkpoint_binding.json') == binding:
            verify_evaluation(evaluation, reference)
            return {'training': str(run), 'evaluation': str(evaluation), 'platform': os_version}
    evaluation = next_directory(directory, 'eval')
    run_command([sys.executable, str(ROOT / 'scripts/evaluate_checkpoints.py'),
                 '--config', str(run / 'input.yaml'), '--model-dir', str(run / 'checkpoints/enzyme' / f'-seed_{seed}'),
                 '--epochs', EPOCH_LIST, '--seeds', SEED_LIST, '--output', str(evaluation),
                 '--compare-audit', str(reference / 'audit.json')], evaluation.with_suffix('.log'))
    verify_evaluation(evaluation, reference)
    if checkpoint_hashes(run, seed) != hashes:
        raise ValueError(f'Evaluation checkpoint changed: {run}')
    write_json(evaluation / 'checkpoint_binding.json', binding)
    return {'training': str(run), 'evaluation': str(evaluation), 'platform': os_version}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=INPUTS)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--strength', type=int, choices=INTERMEDIATE)
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    inputs, output = args.inputs.resolve(), args.output.resolve()
    prep, configs, files, endpoints, current_source, packages = preflight(inputs)
    platforms = sorted({model['platform'] for arm in endpoints.values() for model in arm.values()} | {platform.platform()})
    print(f'Inputs, diagnostics and reference runs verified. Recorded platforms: {", ".join(platforms)}.', flush=True)
    if args.check_only:
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'study.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = output / 'inputs.json'
        frozen = {'inputs': str(inputs), 'preparation_sha256': digest(inputs / 'preparation.json'),
                  'split_audit_sha256': digest(inputs / 'split_audit.json'),
                  'launcher_sha256': digest(Path(__file__))}
        if manifest.exists():
            if load(manifest) != frozen:
                raise ValueError('Inputs or launcher changed since the first invocation')
        else:
            write_json(manifest, frozen)
            shutil.copyfile(__file__, output / 'run_study.py')
            shutil.copyfile(inputs / 'preparation.json', output / 'preparation.json')
            shutil.copyfile(inputs / 'split_audit.json', output / 'split_audit.json')
        for p in (INTERMEDIATE if args.strength is None else (args.strength,)):
            for seed in (SEEDS if args.seed is None else (args.seed,)):
                directory = output / f'p{p:03}/seed_{seed}'
                print(f'Checking or running strength {p}%, training seed {seed}', flush=True)
                model = run_model(directory, seed, configs[p], files[p], endpoints[0][seed], current_source, packages)
                receipt = directory / 'completed.json'
                if receipt.exists():
                    if load(receipt) != model:
                        raise ValueError(f'Completion record differs from validated model: {receipt}')
                else:
                    write_json(receipt, model)
                print(f'Completed {directory}', flush=True)


if __name__ == '__main__':
    main()
