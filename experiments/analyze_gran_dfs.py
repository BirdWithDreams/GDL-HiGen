"""Compare completed DFS GRAN baselines against existing seven-layer orderings."""
import argparse
from pathlib import Path
import hashlib
import statistics
from zipfile import ZipFile

from experiments.gran_comparison.analyze import collect, summarize
from experiments.gran_7layer.analyze import collect_gran
from experiments.gran_7layer.inputs import EPOCHS, GEN_SEEDS, METRICS, ROOT, SAMPLE_COUNT, TRAIN_SEEDS, digest, write_json
from experiments.gran_7layer.run_study import read, verify_evaluation, verify_training
from experiments.gran_dfs.run_study import HIGEN, PRIOR, verify_dfs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--report', type=Path, required=True)
    args = p.parse_args()
    study = args.study.resolve()
    plan = read(study / 'study.json')
    inputs = Path(plan['input'])
    manifest = verify_dfs(inputs)
    if (plan['smoke'] or plan['model'] != 'seven-layer GRAN' or plan['training_seeds'] != list(TRAIN_SEEDS)
            or plan['generation_seeds'] != list(GEN_SEEDS) or plan['epochs'] != list(EPOCHS)
            or plan['samples'] != SAMPLE_COUNT or plan['manifest_sha256'] != digest(inputs / 'dfs_manifest.json')):
        raise ValueError('Study plan differs from declared DFS comparison')
    with ZipFile(study / 'source.zip') as archive:
        if {n: hashlib.sha256(archive.read(n)).hexdigest() for n in archive.namelist()} != plan['source']:
            raise ValueError('DFS source archive differs from plan')
    prior_plan, cells = collect(HIGEN)
    collect_gran(PRIOR, prior_plan, cells)
    old = summarize(cells)
    previous_baseline = dict(cells['gran']['bfsdc'])
    reference_settings = read(Path(cells['higen']['bfsdc'][TRAIN_SEEDS[0]]['evaluation']) / 'audit.json')['settings']
    for seed in TRAIN_SEEDS:
        receipt = read(study / 'gran/dfs' / f'seed_{seed}/completed.json')
        train, evaluation = Path(receipt['training']), Path(receipt['evaluation'])
        training = verify_training(train, Path(manifest['arm']), 'gran', seed, EPOCHS)
        settings, result = verify_evaluation(evaluation, train, Path(manifest['arm']), 'gran', EPOCHS,
                                              GEN_SEEDS, SAMPLE_COUNT)
        audit = read(evaluation / 'audit.json')
        if (training['dfs_manifest_sha256'] != plan['manifest_sha256']
                or audit['dfs_manifest_sha256'] != plan['manifest_sha256']
                or settings != reference_settings or settings != receipt['settings']
                or receipt['checkpoint_sha256'] != training['checkpoints']
                or receipt['results_sha256'] != digest(evaluation / 'results.json')
                or receipt['audit_sha256'] != digest(evaluation / 'audit.json')):
            raise ValueError(f'DFS provenance or evaluation differs: {seed}')
        values = {m: [result['test'][str(s)][m] for s in GEN_SEEDS] for m in METRICS}
        cells['gran']['bfsdc'][seed] = {'training': str(train), 'evaluation': str(evaluation),
            'selected_epoch': result['selected_epoch'], 'elapsed_training_seconds': training['elapsed_seconds'],
            'test_mean': {m: statistics.mean(v) for m, v in values.items()},
            'generation_sd': {m: statistics.stdev(v) for m, v in values.items()}}
    result = summarize(cells)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / 'comparison.json', {'gran_dfs_vs_fixed_hierarchy': result,
                                                  'previous_bfsdc_baseline': previous_baseline,
                                                  'new_dfs_baseline': cells['gran']['bfsdc'], 'models': cells})
    lines = ['# Exploratory GRAN DFS baseline comparison', '',
             'This comparison uses the seven-layer GRAN DFS baseline with the existing fixed-hierarchy '
             'permutation models and existing HiGen BFSDC baseline. This baseline substitution was proposed '
             'after the prior results were inspected. The descriptive bootstrap and 0.005 threshold below '
             'were specified for the original shared-baseline study. Interpret them as exploratory here.', '',
             '| Metric | HiGen mean signed Δ | GRAN mean signed Δ | HiGen mean absolute Δ | GRAN mean absolute Δ | '
             'HiGen − GRAN absolute Δ | Descriptive 95% range |', '| --- | ---: | ---: | ---: | ---: | ---: | --- |']
    for metric, row in result['metrics'].items():
        higen, gran = row['models']['higen'], row['models']['gran']
        low, high = row['descriptive_bootstrap_range']
        lines.append(f"| {metric} | {higen['mean_signed_change']:+.6f} | {gran['mean_signed_change']:+.6f} | "
                     f"{higen['mean_absolute_change']:.6f} | {gran['mean_absolute_change']:.6f} | "
                     f"{row['mean_difference_in_absolute_change']:+.6f} | {low:+.6f} to {high:+.6f} |")
    lines += ['', 'The three DFS models use the same topology-grouped split, generation seeds, validation '
              'checkpoint selection and common MMD evaluator as the existing seven-layer study. See '
              f'`{args.output / "comparison.json"}` for per-model scores, generation SDs, selected epochs '
              'and individual paired shifts. The permutation models keep communities contiguous, while '
              'the DFS baseline traverses the whole graph. The paper does not specify its random ordering '
              'algorithm or checkpoint rule. This is a local follow-up, with three training seeds, three '
              'permutation seeds and reused HiGen models.', '']
    with args.report.open('x') as stream:
        stream.write('\n'.join(lines))
    print(f'Wrote {args.report} and {args.output / "comparison.json"}')


if __name__ == '__main__':
    main()
