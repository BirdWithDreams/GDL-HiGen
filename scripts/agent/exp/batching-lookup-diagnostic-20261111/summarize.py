"""Summarize saved, deterministic checkpoint A/B diagnostics only."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
NAMES = ['R1-early','R1-final','R2-final','R5-final','R9-273600','R10-38400']
results = [json.loads((HERE/f'{name}.json').read_text()) for name in NAMES]
for result in results:
    assert result['model_unchanged']
    assert result['full_validation']['max_abs_nll_change'] == 0
    assert result['full_validation']['max_abs_coarse_head_change'] == 0
    assert result['generation']['all_identical']
    assert all(v['wrong_indices']==0 for v in result['generation']['lookups'].values())
    for split in ('train','validation'):
        assert result[split]['invariance']['first_graph_original_vs_corrected_max'] == 0
        assert result[split]['changes_second_slot']['multinomial_logits_abs']['max'] == 0
    for batch in result['full_validation']['paired_full_model']:
        for component in ('leaf_community_nll','leaf_bipart_nll'):
            assert batch['original_components'][component] == batch['corrected_components'][component]
rows = []
for r in results:
    for split in ('train','validation'):
        s = r[split]
        nll = s['coarse_batch_nll']
        delta = np.asarray([x['corrected_second_nll']-x['original_second_nll'] for x in s['per_graph']])
        rng = np.random.default_rng(1234)
        # Reciprocal A/B and B/A observations share partners: resample whole pairs.
        pair_delta = delta.reshape(-1,2).mean(1)
        ci = np.quantile(pair_delta[rng.integers(0,len(pair_delta),(2000,len(pair_delta)))].mean(1), [.025,.975])
        rows.append({'checkpoint':r['checkpoint'],'step':r['step'],'split':split,'graphs':s['graphs'],
                     'coarse_original':nll['original'],'coarse_corrected':nll['corrected'],
                     'coarse_percent_change':100*(nll['corrected']/nll['original']-1),
                     'second_slot_nll_mean_abs_change':s['nll_abs_change']['mean'],
                     'second_slot_fraction_improved':s['fraction_nll_improved'],
                     'second_slot_mean_delta':float(delta.mean()),
                     'second_slot_mean_delta_ci95_low':float(ci[0]),'second_slot_mean_delta_ci95_high':float(ci[1]),
                     'mixture_tv_mean':s['changes_second_slot']['mixture_tv']['mean'],
                     'mixture_argmax_change_pct':100*s['changes_second_slot']['mixture_argmax_changed']['mean'],
                     'expected_count_abs_mean':s['changes_second_slot']['mixture_count_expectation_abs']['mean'],
                     'expected_count_abs_p95':s['changes_second_slot']['mixture_count_expectation_abs']['p95'],
                     'selected_expected_count_abs_mean':s['changes_second_slot']['selected_count_expectation_abs']['mean']})
with (HERE/'summary.csv').open('w',newline='') as f:
    writer = csv.DictWriter(f,fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axs = plt.subplots(1,3,figsize=(15,4.6),layout='constrained')
labels = ['R1 early','R1 final','R2 final','R5 final','R9 273.6k','R10 38.4k']
xx = np.arange(len(labels))
for ax,split,title in zip(axs[:2],('train','validation'),('Training subset (128 graphs)','Validation (32 graphs)')):
    selected = [r for r in rows if r['split']==split]
    ax.bar(xx-.19,[r['coarse_original'] for r in selected],.38,label='Original',color='#bb5954')
    ax.bar(xx+.19,[r['coarse_corrected'] for r in selected],.38,label='Corrected',color='#277b91')
    ax.set_title(title)
    ax.set_ylabel('Coarse normalized NLL, paired batches')
    ax.set_xticks(xx,labels,rotation=35,ha='right')
    ax.grid(axis='y',alpha=.2)
axs[0].legend(frameon=False)
val = [r for r in rows if r['split']=='validation']
axs[2].bar(xx,[r['expected_count_abs_mean'] for r in val],color='#277b91')
axs[2].set_title('Affected second position, validation')
axs[2].set_ylabel('Mean absolute change in expected allocation')
axs[2].set_xticks(xx,labels,rotation=35,ha='right')
axs[2].grid(axis='y',alpha=.2)
fig.suptitle('Frozen weights: parent lookup sensitivity in paired source-graph batches',fontsize=14)
fig.savefig(HERE/'lookup_effect.png',dpi=190)
fig.savefig(HERE/'lookup_effect.pdf')

lines = [
'# Frozen-checkpoint batching lookup diagnostic — 11 November 2026',
'',
'The lookup bug measurably changes coarse predictions and teacher-forced loss in batches containing multiple source graphs. Correcting it at evaluation time does not repair the existing checkpoints: the single-source-graph validation and generation paths already select the correct parent.',
'',
'Only local inference was run. Six existing checkpoint files were downloaded and verified against remote SHA-256 digests. No optimizer was created, no checkpoint was changed, no repository model file was edited, no cluster job was submitted or modified, and no W&B run or metric was written. Every model state (including buffers) and checkpoint digest was verified unchanged after measurement.',
'',
'## Comparison and protocol mapping',
'',
'Paper equations (5)–(6) condition the binomial and mixture heads on the parent of the generated community. The original lookup at model_higen.py:606 uses local part_id against a concatenated parent batch. Training collation offsets parent_node_id, but leaves part_id local. The isolated process-local patch instead uses parent_node_id[ptr[:-1]]. It preserves part_id and all loss normalization. Assertions check nonempty prefixes, consistent parent IDs within each prefix, and index bounds.',
'',
'All six checkpoints share the same model configuration: two levels, width 128, eight GPS layers, 20 mixtures, cat72, b10_m12_s1, BiasedTransformer, 201-column input padding, [6,201] generation caps and physical batch two. R2 differs in optimizer weight decay; R5/R9/R10 use the larger training set and R10 accumulation ten. These optimizer/data choices do not change the inference architecture. The three source-file hashes recorded in every result match the previously retrieved running source snapshot.',
'',
'Each checkpoint was evaluated on all 128 original training graphs (a subset of the 1,280-graph dataset for R5/R9/R10) and all 32 original validation graphs. Prefixes were constructed once, then cloned for every forward because collation and loss calculation mutate inputs. One seeded random matching was used within each split; each pair was evaluated in both orders under both lookup policies, so every graph occupied the erroneous second position once. Single-graph coarse predictions served as the partner-invariance control. Full-model single-graph validation was evaluated under both policies; four full paired forwards per policy additionally checked the leaf components.',
'',
'All inference used eval mode, no gradients, float32, TF32 enabled, deterministic PyTorch operations and CUBLAS_WORKSPACE_CONFIG=:4096:8 on a local RTX 3060 Ti. This freezes numerical randomness for the A/B comparison; it is not a change to production settings. Local filename order and prefixes need not match the running monitor, and GPU/software differences can affect absolute results. These are controlled diagnostics, not a new exact reproduction or a replacement for logged scores.',
'',
'## Paired-batch coarse loss',
'',
'Lower is better. Values are the actual repository-normalized coarse loss averaged over both pair orders, including the unaffected first position. They are not full-model NLL or conventional per-edge log likelihood.',
'',
'| Checkpoint | Step | Training: original → corrected | Change | Validation: original → corrected | Change |',
'|---|---:|---:|---:|---:|---:|',
]
for r in results:
    tr,va = [next(x for x in rows if x['checkpoint']==r['checkpoint'] and x['split']==s) for s in ('train','validation')]
    lines.append(f"| {r['checkpoint']} | {r['step']:,} | {tr['coarse_original']:.5f} → {tr['coarse_corrected']:.5f} | {tr['coarse_percent_change']:+.2f}% | {va['coarse_original']:.5f} → {va['coarse_corrected']:.5f} | {va['coarse_percent_change']:+.2f}% |")
lines += ['', '## Prediction changes in the affected second position', '',
          'Validation prefixes only. Mixture TV is half the L1 distance between mixture probabilities. Expected allocation is remaining weight times the mixture-weighted binomial probability, in edge-weight units; it is not an observed change in generated edges. The released sampler selects the largest-probability mixture, so its mixture-switch rate is shown separately.', '',
          '| Checkpoint | Mean mixture TV | Mixture choice changed | Mean absolute expected allocation change | 95th percentile | Mean absolute per-graph coarse NLL change | Graphs with lower NLL |',
          '|---|---:|---:|---:|---:|---:|---:|']
for r in val:
    lines.append(f"| {r['checkpoint']} | {r['mixture_tv_mean']:.4f} | {r['mixture_argmax_change_pct']:.1f}% | {r['expected_count_abs_mean']:.2f} | {r['expected_count_abs_p95']:.2f} | {r['second_slot_nll_mean_abs_change']:.4f} | {100*r['second_slot_fraction_improved']:.1f}% |")
lines += ['', 'Absolute changes are included because signed averages can hide improvements and degradations on different graphs. These effects are conditional on one partner per graph; they do not average over every possible training partner. Descriptive bootstrap intervals for the signed second-position mean change are included in summary.csv. They resample whole matched pairs to retain dependence between the reciprocal observations; they do not include uncertainty over pair matching or training seeds.', '',
          'Across both splits and all checkpoints, the unaffected first graph and coarse multinomial logits have exactly zero original/corrected difference. Corrected paired predictions agree with singleton predictions up to batch-shape floating-point differences (maximum binomial-logit difference '+f"{max(r[s]['invariance']['corrected_vs_single_bn_max'] for r in results for s in ('train','validation')):.6g}"+'). All reported A/B effects compare identical batch shapes, so this singleton-versus-pair rounding difference is not included in the measured lookup effect.', '',
          '## Single-graph validation and generation', '',
          '| Checkpoint | Full validation NLL, original | Corrected | Maximum per-graph NLL difference | Identical generated hierarchies | Largest MMD difference ×1000 |',
          '|---|---:|---:|---:|---:|---:|']
for r in results:
    f,g = r['full_validation'],r['generation']
    scores = g['validation_mmd_x1000']
    max_delta = max(abs(scores['original'][m]-scores['corrected'][m]) for m in scores['original'])
    lines.append(f"| {r['checkpoint']} | {f['original_nll']:.8f} | {f['corrected_nll']:.8f} | {f['max_abs_nll_change']:.3g} | {g['identical_hierarchies']}/{g['count']} | {max_delta:.3g} |")
lines += ['',
'Generation used eight roots per checkpoint with seed 1234, comparing every node and weighted edge at both hierarchy levels. All checkpoints used the same original-128 empirical root/community-size prior. For R5/R9/R10 this differs from the production large-data prior: the generated MMD values demonstrate lookup equivalence, not production sampling quality. All four TV-kernel MMD metrics were recomputed against the same 32 validation graphs, including ORCA. Per-policy values are saved in each checkpoint JSON.',
'',
'Graph_Gen_MultiLevels.generate loops over source roots individually (model_higen.py:114), even when passed multiple roots. Within a source graph, part_id and parent_node_id[ptr[:-1]] agree, including when some communities have already completed. The existing SBMEvaluator also evaluates teacher-forced losses one source graph at a time (utils/sbm_monitor.py:155–156). The lookup instrumentation records zero mismatched indices on these paths. The observed equivalence therefore has a code-level explanation and is not just a small-sample failure to detect an effect.',
'',
'The nondeterministic two-graph pilot produced tiny NLL differences and different samples despite zero parent-index mismatches. Enabling deterministic operations removed those differences. Both pilot logs/results are retained; uncontrolled same-seed sample changes should not be attributed to the lookup patch.',
'',
'## What this establishes',
'',
'The defect is active in the training input path, and the frozen checkpoints can be sensitive to it. It introduces irrelevant partner-dependent conditioning in half of source graphs in a physical batch of two. Accumulating ten such microbatches does not fix it. The affected graph-level context drives coarse binomial/self-weight and mixture heads; multinomial allocation logits are an unchanged control. In the active leaf Bernoulli branch the incorrectly computed graph context is not consumed by its heads.',
'',
'The prefix embedding, remaining budget, total budget, and per-edge parent lookup remain correct. Consequently the model retains useful and partly redundant conditioning even in the corrupted second position. This is a plausible reason sensitivity can be modest; this diagnostic does not identify which features the model learned to rely on.',
'',
'The full objective averages the coarse and leaf levels, so an isolated change in the coarse loss contributes half that absolute change to the full objective on the same paired inputs. The large relative coarse percentages should not be reported as equal percentage improvements of full-model loss. Four full-model paired checks per checkpoint verify unchanged leaf losses. Indirect training effects remain possible through shared embeddings and through coarse graphs supplied to the leaf generator at sampling time.',
'',
'Applying the correction only to existing-checkpoint evaluation cannot improve the reported single-graph validation curves or generated-graph MMD. Those paths already avoid the bug. The poor existing sampling scores therefore cannot be dismissed as a direct evaluation lookup artifact.',
'',
'This comparison cannot measure how much the bug damaged training, or how much a clean retraining would improve final quality. Existing weights were fitted under the faulty conditioning; post-hoc correction can lower or raise teacher-forced loss. The evidence supports a real implementation defect and a material training confound, but does not establish that the paper method is intrinsically ineffective or that fixing this one bug would reproduce the paper.',
'',
f'![Checkpoint lookup effects]({(HERE/"lookup_effect.png").as_posix()})',
'',
'Files: compare_lookup.py is the complete diagnostic; summary.csv contains compact measures and descriptive paired intervals; each checkpoint JSON contains graph-level records, prediction statistics, exact hashes and invariance checks; *-generated.pkl preserves both sets of generated hierarchies. comparison-optimized.log records completion. The earlier comparison.log was an interrupted local diagnostic before avoiding unnecessary leaf collation; no production process was interrupted.',
]
(HERE/'analysis.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps(rows,indent=2))
