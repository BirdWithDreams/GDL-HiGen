"""Verify immutable inputs, reference consistency, and baseline reproducibility."""
import argparse
import json
from pathlib import Path

import audit


def main(results):
    integrity = json.loads((results/'integrity.json').read_text())
    changed = [p for p,h in integrity['guarded_files'].items() if audit.sha(audit.ROOT/p) != h]
    assert not changed, changed
    source = json.loads((results/'sources.json').read_text())
    # Repeat one full 60-sample baseline seed per family. Compare all graph
    # signatures and all source choices/switching diagnostics, not just means.
    checks = []
    for name,path in audit.DATASETS.items():
        manifest=audit.read_json(audit.ROOT/path/'manifest.json')
        raw=audit.load(audit.ROOT/path/'raw_graphs.pickle')
        cohort=dict(raw=raw,manifest=manifest,ids=manifest.get('source_ids',list(range(120))),
                    train=[raw[i] for i in manifest['splits']['train']])
        sets,diag=audit.baselines(cohort,audit.BASELINE_SEEDS[0])
        for method,graphs in sets.items():
            file=results/'baselines'/name/f'{method}-{audit.BASELINE_SEEDS[0]}.pickle.xz'
            saved=audit.load(file);meta=json.loads(file.with_suffix('.json').read_text())
            assert [audit.graph_signature(g,True) for g in graphs] == [audit.graph_signature(g,True) for g in saved]
            assert diag == meta['training_source_draws']
            assert set(d['source_id'] for d in diag) <= set(source[name]['split_source_ids']['train'])
            checks.append(dict(dataset=name,method=method,graphs=60,exact_replay=True))
    # Every stored graph/checkpoint comparison uses the fixed reference count.
    runs=[json.loads(line) for line in (results/'runs.jsonl').read_text().splitlines()]
    assert len(runs)==115 and all(r['historical_mmd_reproduced'] for r in runs)
    assert all(r['metrics']['reference_count']==24 and r['metrics']['generated_count']==60 for r in runs)
    assert all('metrics_unavailable' not in r['metrics'] for r in runs)
    for r in runs:
        old=json.loads((audit.ROOT/r['original_metrics_file']).read_text())
        assert abs(old['node_count_wasserstein']-r['metrics']['nodes_w1'])<1e-12
        raw=audit.load(audit.ROOT/audit.DATASETS[r['dataset']]/'raw_graphs.pickle')
        train_positions=source[r['dataset']]['splits']['train']
        allowed={(2,len(raw[i]),raw[i].number_of_edges(),2*raw[i].number_of_edges()) for i in train_positions}
        if r['scope']=='extended':
            sampling=audit.read_json(audit.ROOT/r['sampling'])
            roots=sampling['root_statistics']
        else:
            trace=audit.read_json(audit.ROOT/r['run_dir']/'-generation60/generation_size_trace.json')['samples']
            assert [row['sample_id'] for row in trace] == list(range(60))
            roots=[(row['sampled_levels'],row['sampled_leaf_nodes'],row['sampled_leaf_weight_sum'],row['sampled_leaf_directed_edges']) for row in trace]
        assert len(roots)==60 and all(tuple(root) in allowed for root in roots),r['id']
    kernel=json.loads((results/'kernel-summary.json').read_text())
    assert kernel['counterexample_value'] < -.15 and len(kernel['actual_negative_biased_comparisons'])==2
    # Quantify weighted-leaf semantics without changing any generated artifact.
    weights=[]
    for r in runs:
        if r['scope']!='historical':continue
        graphs=audit.load(audit.ROOT/r['generated'])
        for i,levels in enumerate(graphs):
            g=levels[-1];w=[float(d.get('edge_weight',d.get('weight',1))) for _,_,d in g.edges(data=True)]
            weights.append(dict(condition=r['condition'],seed=r['seed'],sample=i,
                                positive_binary_edges=sum(x>0 for x in w),weighted_mass=sum(w),
                                edges_with_weight_above_one=sum(x>1 for x in w),maximum_weight=max(w,default=0)))
    audit.write_csv(results/'historical-weight-diagnostics.csv',weights)
    assert all(audit.sha(audit.ROOT/p)==h for p,h in audit.GUARDS.items())
    result=dict(all_input_hashes_unchanged=True,guarded_files=len(integrity['guarded_files']),
                supplementary_input_hashes=audit.GUARDS,
                all_115_reference_and_count_checks_pass=True,all_115_original_mmd_and_node_w1_reproduced=True,
                all_115_root_draws_match_training_joint_statistics=True,
                exact_baseline_replays=checks,kernel_counterexample_and_real_negatives_verified=True,
                current_script_hashes={p.name:audit.sha(p) for p in audit.HERE.glob('*.py')})
    audit.write_json(results/'verification.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',default=str(audit.HERE/'results-v2'))
    args=parser.parse_args();target=Path(args.results).resolve()
    if not target.is_relative_to(audit.HERE):parser.error('Output must be inside evaluation-audit')
    main(target)
