"""Verify the completed BFSDC source models and their native samples for reuse."""
from pathlib import Path
import json

from experiments.global_ordering.run_study import reference_path
from experiments.partial_ordering.run_study import (
    loader_order, matching_config, ORCHESTRATOR, verify_training,
)
from experiments.gran_comparison.inputs import BASE, EPOCHS, GEN_SEEDS, ROOT, SAMPLE_COUNT, TRAIN_SEEDS, digest, inventory

BASELINE_STUDY = ROOT / 'exp/community_block_study_20261117'


def native_sample(directory, epoch, seed):
    return directory / f'epoch_{epoch}_seed_{seed}/gen_graphs_epoch_{epoch:07}.pickle.xz'


def archived_baselines(arm, source, environment):
    cache = ROOT / BASE
    files = {**inventory(arm / 'enzyme'), 'split_manifest.json': digest(arm / 'enzyme/split_manifest.json')}
    current_source = {p: h for p, h in source.items()
                      if not p.startswith('experiments/') and p != ORCHESTRATOR}
    packages = '\n'.join(environment['packages']) + '\n'
    expected = json.loads((arm / 'ordered_graphs.json').read_text())
    config = matching_config(arm / 'config.yaml')
    archives = {}
    for seed in TRAIN_SEEDS:
        run = reference_path(BASELINE_STUDY, 'training', seed)
        evaluation = reference_path(BASELINE_STUDY, 'evaluation', seed)
        trained_on = verify_training(run, seed, None, cache, files, config, current_source, packages)
        orders = loader_order(run, cache)
        if any(dict(orders[k]) != {p: row['id'] for p, row in entries.items()}
               or len(orders[k]) != len(entries) for k, entries in expected.items()):
            raise ValueError(f'Archived loader differs from prepared BFSDC graphs: {run}')
        directory = run / 'checkpoints/enzyme' / f'-seed_{seed}'
        checksums = {str(e): digest(directory / f'model_snapshot_{e:07}.pth') for e in EPOCHS}
        binding = json.loads((evaluation / 'resume_evaluation_provenance.json').read_text())
        audit = json.loads((evaluation / 'audit.json').read_text())
        settings = audit['settings']
        if (Path(binding['training_run']).resolve() != run.resolve() or binding['checkpoint_sha256'] != checksums
                or audit['split']['manifest_sha256'] != files['split_manifest.json']
                or settings['requested_graphs'] != SAMPLE_COUNT or settings['generation_batch_size'] != 1
                or settings['generation_completion'] != 'NumEdges_None' or settings['is_connected_graph']
                or settings['is_test_ER'] or settings['hierarchy_levels'] != 2
                or any(settings['source_sha256'][p] != source[p] for p in ('higen_runner.py', 'utils/graph_helper.py'))):
            raise ValueError(f'Archived generation does not match BFSDC comparison settings: {evaluation}')
        rows = [row for row in audit['runs'] if row['phase'] == 'validation']
        if (len(rows) != len(EPOCHS) * len(GEN_SEEDS)
                or {(r['epoch'], r['seed']) for r in rows} != {(e, s) for e in EPOCHS for s in GEN_SEEDS}
                or any(r['generation']['valid_nonempty'] != SAMPLE_COUNT for r in rows)):
            raise ValueError(f'Archived BFSDC samples are incomplete: {evaluation}')
        archives[str(seed)] = {
            'training': str(run), 'checkpoint_dir': str(directory), 'evaluation': str(evaluation),
            'training_platform': trained_on, 'checkpoints': checksums,
            'sample_sha256': {f'{e}:{s}': digest(native_sample(evaluation, e, s)) for e in EPOCHS for s in GEN_SEEDS},
        }
    return archives
