"""Compare newly trained seven-layer GRAN models with the completed HiGen runs."""
import argparse
import hashlib
from pathlib import Path
import statistics
from zipfile import ZipFile

from experiments.gran_comparison.analyze import collect as collect_prior, report, summarize
from experiments.gran_7layer.inputs import EPOCHS, GEN_SEEDS, METRICS, ORDERS, ROOT, SAMPLE_COUNT, TRAIN_SEEDS, digest, write_json
from experiments.gran_7layer.run_study import read, verify_evaluation, verify_inputs, verify_training


def collect_gran(study, prior_plan, cells):
    plan = read(study / 'study.json')
    if (plan['smoke'] or plan['models'] != ['gran'] or plan['orders'] != ORDERS
            or plan['training_seeds'] != list(TRAIN_SEEDS) or plan['generation_seeds'] != list(GEN_SEEDS)
            or plan['epoch_candidates'] != list(EPOCHS) or plan['samples'] != SAMPLE_COUNT
            or plan['decision'] != prior_plan['decision'] or plan['inputs'] != prior_plan['inputs']
            or plan['input_sha256'] != prior_plan['input_sha256']):
        raise ValueError('Seven-layer study and original study protocols differ')
    inputs = Path(plan['inputs'])
    verify_inputs(inputs)
    with ZipFile(study / 'source.zip') as archive:
        if {n: hashlib.sha256(archive.read(n)).hexdigest() for n in archive.namelist()} != plan['source_files']:
            raise ValueError('Seven-layer source archive differs from plan')
    higen_audit = read(Path(cells['higen']['bfsdc'][TRAIN_SEEDS[0]]['evaluation']) / 'audit.json')
    for order in ORDERS:
        for seed in TRAIN_SEEDS:
            receipt = read(study / 'gran' / order / f'seed_{seed}/completed.json')
            training, evaluation = Path(receipt['training']), Path(receipt['evaluation'])
            train = verify_training(training, inputs / order, 'gran', seed, EPOCHS)
            config = read_yaml(training / 'runtime_config.yaml')
            if config['model']['num_GNN_layers'] != 7 or config['model']['hidden_dim'] != 128:
                raise ValueError(f'Unexpected GRAN architecture: {training}')
            settings, result = verify_evaluation(evaluation, training, inputs / order, 'gran', EPOCHS,
                                                 GEN_SEEDS, SAMPLE_COUNT)
            if (settings != higen_audit['settings'] or settings != receipt['settings']
                    or receipt['checkpoint_sha256'] != train['checkpoints']
                    or receipt['audit_sha256'] != digest(evaluation / 'audit.json')
                    or receipt['results_sha256'] != digest(evaluation / 'results.json')):
                raise ValueError(f'Incompatible or changed evaluation: {evaluation}')
            scores = {m: [result['test'][str(s)][m] for s in GEN_SEEDS] for m in METRICS}
            audit = read(evaluation / 'audit.json')
            native = [row['native'] for row in audit['runs'] if row['phase'] == 'validation']
            cells['gran'][order][seed] = {
                'training': str(training), 'evaluation': str(evaluation),
                'elapsed_training_seconds': train['elapsed_seconds'],
                'training_platform': plan['environment']['platform'],
                'reused_training_and_samples': False,
                'selected_epoch': result['selected_epoch'],
                'test_mean': {m: statistics.mean(v) for m, v in scores.items()},
                'generation_sd': {m: statistics.stdev(v) for m, v in scores.items()},
                'validation_generations': len(native), 'test_scoring_passes': len(GEN_SEEDS),
                'native_self_loops_removed': sum(row['self_loops_removed'] for row in native),
                'native_generated_node_range': [min(n for row in native for n in row['node_counts']),
                                                max(n for row in native for n in row['node_counts'])],
                'native_graphs_with_isolates': sum(c > 0 for row in native for c in row['isolate_counts']),
            }
    return plan


def read_yaml(path):
    import yaml
    return yaml.safe_load(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True, help='Seven-layer GRAN study')
    parser.add_argument('--higen-study', type=Path, default=ROOT / 'exp/gran_comparison_study_reuse_20261122')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.report.exists():
        parser.error('Use new output and report paths')
    prior_plan, cells = collect_prior(args.higen_study.resolve())
    plan = collect_gran(args.study.resolve(), prior_plan, cells)
    comparison = summarize(cells)
    args.output.mkdir(parents=True)
    result_file = args.output / 'comparison.json'
    write_json(result_file, {'models': cells, **comparison})
    report(args.report, args.study.resolve(), plan, cells, comparison, result_file)
    with args.report.open('a') as stream:
        stream.write(f'\nSeven-layer GRAN was compared with the completed HiGen models and evaluations from '
                     f'`{args.higen_study.resolve()}`. GRAN uses seven GNN layers and width 128 as '
                     'reported for ENZYMES. The fixed-hierarchy ordering policy, single-order objective, '
                     'dataset and selection procedure are local experimental choices.\n')
    print(f'Wrote {args.report} and {result_file}')


if __name__ == '__main__':
    main()
