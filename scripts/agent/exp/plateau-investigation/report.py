import csv
import json
from pathlib import Path
import numpy as np
p=Path('exp/plateau-investigation')
objective=json.loads((p/'plateau-objective-fixed/objective.json').read_text())
structures=json.loads((p/'structure_means.json').read_text())
samplers={}
for label,folder in [('Released sampler','released'),('Direct ancestral draws','ancestral'),('Leaf temperature 1.25','temperature125')]:
    rows=json.loads((p/f'plateau-sampling-{folder}/sampling.json').read_text())
    assert len(rows)==3 and {r['seed'] for r in rows}=={1234,2345,3456}
    samplers[label]={metric:float(np.mean([r['metrics'][metric] for r in rows])) for metric in rows[0]['metrics']}
    print(label,samplers[label])
(p/'sampler_means.json').write_text(json.dumps(samplers,indent=2))
with (p/'sampler_means.csv').open('w',newline='') as file:
    writer=csv.DictWriter(file,fieldnames=['policy','mmd_degree','mmd_clustering','mmd_4orbits','mmd_spectral'])
    writer.writeheader()
    writer.writerows({'policy':name,**row} for name,row in samplers.items())
for row in objective:
    assert np.isfinite(row['mean_normalized_objective'])
    levels=row['levels_total_community_bipartite']
    assert np.isclose(row['mean_normalized_objective'],np.mean([v[0] for v in levels]))
    assert all(np.isclose(v[0],v[1]+v[2]) for v in levels)
with (p/'objective.csv').open('w',newline='') as file:
    writer=csv.DictWriter(file,fieldnames=['epoch','split','graphs','normalized_objective','coarse_community','leaf_community','leaf_bipartite'])
    writer.writeheader()
    writer.writerows({'epoch':r['epoch'],'split':r['split'],'graphs':r['graphs'],
      'normalized_objective':r['mean_normalized_objective'],
      'coarse_community':r['levels_total_community_bipartite'][0][1],
      'leaf_community':r['levels_total_community_bipartite'][1][1],
      'leaf_bipartite':r['levels_total_community_bipartite'][1][2]} for r in objective)
table='| Epoch | Train objective | Validation objective |\n|---:|---:|---:|\n'
for epoch in (250,1000,2000,5000):
    train=next(r for r in objective if r['epoch']==epoch and r['split']=='train')
    dev=next(r for r in objective if r['epoch']==epoch and r['split']=='validation')
    table+=f"| {epoch} | {train['mean_normalized_objective']:.4f} | {dev['mean_normalized_objective']:.4f} |\n"
sampling_table='| Policy at epoch 1000 | Degree | Clustering | Orbit | Spectral |\n|---|---:|---:|---:|---:|\n'
for name,row in samplers.items():
    sampling_table+='| '+name+' | '+' | '.join(f"{row[key]:.6f}" for key in ('mmd_degree','mmd_clustering','mmd_4orbits','mmd_spectral'))+' |\n'
report="""**SBM HiGen plateau investigation, November 8, 2026**

The strongest measured explanation is overfitting of the leaf-community edge model. Improving its objective on observed graph prefixes does not imply that generated graph statistics will improve on unseen graphs. Sampling choices and a remaining attention-mask departure add uncertainty to the paper comparison.

The fixed checkpoints were evaluated on all 128 training and 32 validation graphs with the same seed, batch size 2, sampled-prefix procedure (at most 50 node positions per graph level) and model evaluation mode. These are the repository's normalized objectives, averaged over levels, rather than unnormalized graph log likelihoods.

"""+table+"""
At epoch 5000 the leaf-community objective was 0.04627 on training and 7.79458 on validation. Coarse-community objectives were 0.03582 and 0.08836. Bipartite objectives were 0.27794 and 0.27575. Thus almost all the train/validation gap is in the Bernoulli leaf-community model. Evaluation-mode training objectives also track the logged training values, supporting the comparison. A separate normalization-statistics ablation was not performed.

During training, community prediction is conditioned on real graph prefixes and real parent graphs. During generation those contexts come from the model. A model can memorize training prefixes and become increasingly confident on them, while its mistakes on unfamiliar prefixes and its generated structures persist. The losses measured here establish a generalization gap. They do not by themselves quantify how much additional error is caused by autoregressive error accumulation.

Saved samples from the three fixed validation sampling seeds show the structural gap. Training/validation within-community edge densities were 0.3060/0.3119. Generated density at epoch 5000 averaged 0.2640. Between-community densities were 0.01086/0.01280 versus 0.00441 for generated graphs at epoch 5000. Across the same requested root statistics, mean generated node counts rose from 107.25 at epoch 1000 to 113.50 at epoch 5000, against a mean requested root-node count of 101.10. Mean graph degree fell from 9.11 to 8.92.

The Bernoulli leaf stopping code checks whether allocated edge count is strictly greater than the parent budget. Saved samples exceeded the within-community budget by about 8.8 edges per graph at epoch 1000 and 15.5 at epoch 5000. Exact equality can therefore trigger another node step. Independently, Bernoulli draws can overshoot a budget within a step. This is a plausible contributor to size drift, but an isolated stopping-rule ablation has not been run. The paper acknowledges cardinality-constrained binary edges as a possible extension, so exact budget preservation should not be assumed for its Bernoulli variant.

The paper's Algorithm 2 describes categorical mixture selection and direct binomial/multinomial draws. The released code instead chooses the highest-weight mixture and, with the effective NumEdges setting, uses binomial modes and the most probable of 50 multinomial samples. The categorical argmax is also present in the authors' current released model code. This is a paper/code discrepancy, not a change newly introduced by this run.

I tested that discrepancy on the saved epoch-1000 weights, with matched root statistics, three seeds and 32 generated graphs per seed, scoring only the 32 validation references. I also tested one modest leaf-logit temperature of 1.25. Runtime diagnostic patches were restricted to the diagnostic processes and recorded with source hashes. Original model files and checkpoints were preserved.

"""+sampling_table+"""
Direct ancestral sampling worsened mean validation MMD on all four metrics, with spectral nearly unchanged. Temperature 1.25 improved degree slightly while worsening the other three averages. Neither is a demonstrated general fix from this test. Three sampling seeds from one trained model provide a bounded diagnostic, not independent training-run replication.

The paper also requires attention in the bipartite Transformer to be restricted to nodes of the same or neighboring communities. The effective Transformer branch passes no such mask. The branch named BiasedTransformer uses the same PyTorch MultiheadAttention module and consumes a mask when one is present, but the model explicitly constructs it only in the training forward path. Changing that configuration name alone would leave a training/generation mismatch. A correction must supply and apply the same community mask in both paths.

The missing attention mask is a fidelity issue but is unlikely to explain the whole plateau. Most coarse graphs are nearly complete. A nontrivial mask is needed for 18/128 training graphs, 1/32 validation graphs, 8/96 generated graphs at epoch 1000 and 7/96 at epoch 5000. Mean excluded community-pair fractions are approximately 1–2.5%.

The next controlled changes should focus on generalization and correct protocol.

1. Run the paper's reduced-width SBM variant as a capacity control. Map the hidden/embedding/GPS widths to 64, keeping data, ordering, output distributions and learning rate fixed. Compare it against the main width-128 run. Appendix D.1 describes reduced width 64 while its Table 6 caption says 62, an inconsistency to record.
2. Separately test the current width-128 model with Adam weight decay 1e-4 instead of zero. This is an exploratory regularization change, not a setting verified from the paper. The current optimizer directly reads train.wd. Track train and validation normalized objectives from the first epochs and sampling MMD every 50 epochs. Use a bounded 1000-epoch pilot for each change, then repeat promising settings with additional training seeds.
3. Implement and verify the paper's bipartite attention mask consistently in training and generation. Keep this a separate comparison from capacity/regularization so its effect can be attributed.
4. Isolate the leaf stopping condition and node-count/budget drift on existing checkpoints before adding any hard size cap or edge clipping. Both would alter the generated distribution. Changing > to >= removes an extra step at exact equality but cannot by itself prevent Bernoulli overshoot.

Continue selecting checkpoints using the declared validation MMD rule. Validation objective is a diagnostic for generalization, and its best epoch need not coincide with the best sample MMD. The exact paper split IDs, preprocessing choices and checkpoint-selection procedure remain unresolved. Our 128/32/40 disjoint protocol also differs from the released overlapping validation cache, so a score gap cannot yet be assigned entirely to the model.

Paper sources are [Algorithm 2 and Appendix C.1](https://arxiv.org/html/2305.19337) and [Appendix D](https://arxiv.org/html/2305.19337#A4). The released sampler is in the [authors' model implementation](https://github.com/Karami-m/HiGen_main/blob/main/model_higen.py).

The diagnostic source is investigate_sbm_plateau.py. Raw objective, structural and sampling records are stored beside this report. No new training run was launched.
"""
(p/'investigation.md').write_text(report)
print('Verified objective decomposition and wrote investigation.md, objective.csv and sampler_means.csv')
