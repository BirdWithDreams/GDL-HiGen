# GPU migration and scientific extensions — proposals only

**No GPU support, experiment configuration or new experimental code was implemented
for this handover. No GPU execution of the corrected main-research runner has been verified.** The native CPU results
remain canonical. Hardware migration and scientific interventions must be separate
reviewed changes, with fresh provenance rather than edits to old identities.

## 1. Actual device audit

| Path / function | Current behavior | Required future review |
|---|---|---|
| `scripts/protocol_training.py::resolve_protocol` | Sets `c.device='cpu'`, `use_gpu=False`, `use_amp=False`; pins OptionA widths64 | A versioned migration runner must expose device explicitly; an original CLI GPU flag is not inherited here |
| `construct_model` | Network and shape-initialization batch explicitly onCPU | Move both consistently; keep training-only initialization and record counts/hashes |
| `train_fixed`, `validate_loss` | Calls dataset `to_device(...,'cpu')` | Audit all graph/features/targets/masks/indices together; preserve validation isolation |
| `scripts/protocol_bn_calibration.py::calibrated_copy` | CPU calibration forward,84 graphs/42 canonical batches, selected BN only | A GPU copy must keep the same scope/order/seed/FP32 behavior; restore all device RNG and prove no weight/buffer leakage |
| `scripts/main_research_v1.py::generate` | Loads state onCPU, constructs roots then `.to('cpu')`; samples CPU PMFs | Explicitly place network/root/nested partitions and inference buffers; maintain root requests and continuous per-device RNG |
| `scripts/extended_training.py::rng_state/restore_rng` | Python,NumPy,Torch **CPU** and dataset NumPy states | Does not persist a CUDA RNG-state list; exact GPU resume requires it, including every used device |
| `trusted_load` / parameter hashes | CPU checkpoint loading; parameter hashing copies tensors toCPU | CPU storage is portable at tensor level; optimizer-state placement must be tested after loading/moving |
| `utils/graph_helper.py`, `utils/higen_data.py` | NetworkX/NumPy/spectral operations and default tensor constructors | CPU preprocessing can remainCPU; implicit constructors and host↔device conversions need branch-specific review, not blanket replacement |
| `scripts/protocol_numerics.py` | Most temporaries use `zeros_like/full_like` and input device | Structurally device-aware, but GPU gradients/precision/support-edge-case tests have not run |
| `main.py` / original runner | Original CLI exposes GPU options | Switching to it would also change training/numerical/provenance protocol; not a substitute for porting the frozen runner |

Source: [fixed runner](../../scripts/protocol_training.py),
[BN calibration](../../scripts/protocol_bn_calibration.py),
[current generation](../../scripts/main_research_v1.py),
[RNG/checkpoint helpers](../../scripts/extended_training.py),
[numerics](../../scripts/protocol_numerics.py),
[root/graph tensors](../../utils/graph_helper.py),
[input batching](../../utils/higen_data.py).

The frozen runner **does not currently support GPU training**, and the current
compatibility wrapper only fixes root edge-mass input type. It is not a GPU port.
Likewise `EXPECTED_MODEL` and `resolve_protocol` explicitly enforce width64; changing
one YAML to128 will be rejected rather than yield a supported capacity comparison.
Absolute paths/environment hashes also block direct relocation to a new server.
These are documented requirements, not bugs silently fixed during this task.

## 2. Server environment and compatibility

Do not assume a GPU model, VRAM size, installed driver or architecture. First inspect
the assigned server and its scheduler policy. The teammate's committed lockfile
uses torch2.8.0/CUDA12.9 and corresponding PyG wheels; it is evidence of that setup,
not proof that this CPU research protocol ran onCUDA.

PyG's official installation page lists torch2.8.* extension variants for CPU,
CUDA12.6/12.8/12.9. Match extension wheels to the exact installed Torch/CUDA build;
`torch-scatter` cannot be copied from an Apple Silicon virtual environment. Pin
PyG2.6.1 and compatible scatter2.1.2 for the nearest migration before contemplating
library upgrades. The project's direct scatter imports make that extension relevant
although recent PyG can operate without all optional extensions. Consult the driver
and wheel support for the actual server, not an assumed toolkit version.
[Official PyG installation](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html).

PyTorch publishes previous-version installation instructions, including2.8.0 CUDA
builds. Choose the supported build based on the server, and record
`torch.__version__`, `torch.version.cuda`, driver, GPU model, Python and extension
versions. Do not upgrade to the current latest libraries simply because an installer
suggests them. [Official previous releases](https://pytorch.org/get-started/previous-versions/).

PyTorch does not promise equal results across CPU/GPU, releases or platforms.
Deterministic settings and matching seeds reduce variability but do not certify
bitwise cross-device equivalence; sparse/scatter kernels can introduce device-specific
behavior. Record TF32/matmul policy, precision and deterministic-algorithm choices;
strict deterministic mode may reject an unsupported operation rather than silently
succeed. [PyTorch reproducibility](https://docs.pytorch.org/docs/2.8/notes/randomness.html).
Sources checked2026-11-26; no installer/model was run for this document.

**WD: future server clone root; read-only hardware/version inspection, not executed.**

```bash
nvidia-smi
python -B -c 'import torch; print(torch.__version__,torch.version.cuda,torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no CUDA")'
python -B -c 'import torch_geometric,torch_scatter; print(torch_geometric.__version__,torch_scatter.__version__)'
```

No exact GPU install command is certified without that hardware/driver information.
The CPU requirements/recorded package inventory are in the reproduction guide;
GPU runtime libraries necessarily change the environment identity.

## 3. Minimal migration readiness procedure (future, not executed)

1. **Agree provenance:** preserve original files; define a hardware-only versioned
   identity and a content-addressed relocation mapping for roots/cache paths. Old
   checkpoint/code hashes stay evidence. Do not hand-edit original manifests.
2. **CPU parity on the server first:** using a new scratch namespace, confirm source
   cohorts/splits, archive hashes, ordering, root fitting and architecture resolve
   as expected. Preserve the distinctions between tensor portability and runner
   identity compatibility. Any helper needed for this is future engineering.
3. **Bounded device checks:** materialize the same initialized model on training-only
   inputs; check every relevant tensor device and lazy branch. Run pure numerical
   support/gradient tests and compare a fixed saved target bank CPU/GPU within
   predeclared tolerances. Inspect finite losses/gradients and parameter counts.
4. **Calibrated inference:** verify dropout off, only selected parent GPS BN changes,
   train-only membership/order, no original-weight/buffer mutation and full CPU/CUDA
   RNG restoration. A shared CPU calibration artifact may itself be a policy change
   relative to a fresh device-specific pass; decide and document deliberately.
5. **Resume parity on one device:** a very short interrupted/uninterrupted test must
   agree in model/Adam/scheduler, sampler cursor, CPU/CUDA RNG and histories under
   the chosen reproducibility contract. Cross-device bitwise resume is not assumed.
6. **Bounded inference interface:** only after agreement, test saved-checkpoint
   generation/journaling and validation routing. Retain failures. Do not fix sizes,
   clip gradients, change sampling, alter completion or tune against test metrics
   while describing this as a hardware migration.
7. **Resource measurement:** profile peak allocated/reserved memory and step timing
   for representative train batches and worst dense/large hierarchies, including
   calibration and decoder paths. Choose scheduling only after measurement.

Gate criteria: finite mathematics and state restoration, unchanged scientific
settings/source identity, complete journal/provenance and explicitly understood
CPU/GPU differences. This is a proposed procedure, not a new executable launcher.

## 4. Candidate scientific extensions

Priorities below target unresolved questions; they are not a request to start a
campaign. Use validation for development and predeclare reporting. Previously
exposed test data cannot become fresh confirmation by changing hardware.

### B — Mode approximation versus actual stochastic decoding (priority1)

- **Question/motivation:** do argmax/best-of-many decisions contribute to the wrong
  size modes and WS0.1 diversity collapse? Mass can be exact with wrong topology.
- **Hypothesis:** genuine ancestral draws increase diversity and alter size/motif
  fidelity, possibly worsening some histogram metrics. Increased variety is not
  automatically better fidelity.
- **Minimal matrix:** WS0 and WS0.1, three existing trained15k models each, two decode
  policies, three independently seeded60-sample sets/model/policy:36 sets/2160 graphs,
  **zero optimizer updates**. A smaller one-family18-set feasibility study is possible.
- **Controls:** identical learned weights, training-fitted PMF, same saved roots,
  BN buffers/policy, bounds and projection/kernel. Match RNG starts but do not pair
  realized graph indices. Record every draw and both basic/weighted validity.
- **Changes required:** new versioned inference entry point. The existing
  `multinomial_sampler(mode=False)` still selects the best of five draws, and
  binomial false also uses best-of-five; mixture argmax is separate. Define whether
  to change mixture selection, count allocation or both. A flag flip alone is not
  the proposed scientifically interpretable intervention.
- **Reuse/metrics:** current checkpoints, inference buffers, source caches, baselines
  and archived main results as context; PSD MMD, W1, community sizes, weight/binary
  counts, triangles, connectivity, validity and exact topology classes.
- **Outcomes/risks:** improvements implicate decoding within this fixed learned
  distribution; no change does not rule out training/capacity effects. Changed
  multiple sampler sites are a bundled policy. CPU execution might suffice;
  GPU is not inherently required. No measured cost for the new policy exists.

### D — Separate training and generation randomness (priority2)

- **Question/hypothesis:** is the small IMDB52202 pair effect stable to generation
  seeds, and how much apparent seed variation is inference Monte Carlo noise?
- **Minimal matrix:** existing six A/B15k checkpoints × three new sampling seeds ×60
  samples =1080 new graphs, no new training. Analyze within-model sampling variation
  separately from matched-model differences. Optional additional training seeds are
  a second, separately budgeted stage, not mixed into this initial control.
- **Controls/changes:** unchanged sampler/calibration/roots/kernel; a new generation
  manifest permitting predeclared repeats and separate output paths is required;
  the existing frozen wrapper pins one sampling seed. Do not overwrite old samples.
- **Reuse/metrics:** six models/BN/caches and existing baseline suite; all primary
  scalar/structural metrics, paired means and variability by both random factors.
- **Interpretation/risks/cost:** distinguishes sampling spread from a fixed hierarchy
  contrast, not population variance over arbitrary SC0 offsets. No optimizer cost
  for the first stage; generation cost/device speed is unmeasured for that design.

### A — Width64 versus128 capacity comparison (priority3)

- **Question/hypothesis:** is poor WS0 reproduction limited by capacity rather than
  its decomposition/decoder? Greater width might help, fail to help, or amplify
  overfitting; training objective improvement alone is insufficient evidence.
- **Minimal strong matrix:** WS0/WS1 × widths64/128 × three seeds =12 fresh matched
  models on the **same device/software**. Use the current CPU64 checkpoints only
  as historical context if the new128 models run onGPU; otherwise device and width
  are confounded. A six-model one-family screen is weaker but smaller.
- **Controls:** same cohorts/splits/hierarchies, optimizer .0001/15k exposure, depth,
  six mixtures, encodings, sampling and no clipping. Compare equal optimizer steps
  and separately report walltime/parameters; equal walltime answers a different RQ.
- **Changes:** new versioned runner/config contract; effective community/GPS/input
  dimensions and materialized counts must be checked. Current resolver rejects128.
- **Metrics/reuse:** current caches/baselines and full main diagnostics. Stronger
  size/motif fidelity supports a capacity contribution; worse/no gain cannot prove
  all capacity choices irrelevant. One LR may interact with width—report that scope
  rather than launch unrestricted width-specific tuning.
- **Cost:**15k×12=180k updates if all fresh. Dominant dense weights roughly scale
  quadratically with width, but exact counts/VRAM need materialization and profiling.
  No128 runtime or VRAM has been measured.

### C — IMDB hierarchy sensitivity at higher capacity (priority4 / combine with A)

- **Question/hypothesis:** does the hierarchy contrast depend on capacity?
- **Minimal contrast:** A/B at128 × three matched seeds =six models. For a genuine
  capacity×hierarchy interaction, widths64/128 × offsets2718/7001 × three seeds =12
  same-device models (180k updates). Reusing CPU64 versus GPU128 is not that control.
- **Controls:** exact cohorts, common A validation representation, root-fit rule,
  initialization pairing, source order, training budget and inference policy. BN
  buffers are derived from changed representations and remain part of the intervention.
- **Changes/reuse:** same width/device versioning as A; original six models and
  coarsening findings provide context, cache artifacts are reused without recoarsening.
- **Metrics/outcomes/risks:** paired PSD MMD/W1/motifs/budgets/diversity plus interaction
  contrasts. A reduced gap can reflect capacity, optimization or normalization
  interaction; neither sign at two fixed offsets generalizes to all SC0 seeds.
  No higher-capacity cost estimate beyond update count is measured.

### E — Alternative completion policies (priority5; methodological change)

- **Question/hypothesis:** would a different stopping/bound policy reduce underfilled
  dense IMDB requests without unacceptable size inflation?
- **Minimal matrix:** six existing IMDB15k models × original/new predeclared policy ×
  three60-sample seeds =2160 graphs, no training if only inference changes. If a
  rule changes training targets/normalization, it is a different experiment entirely.
- **Controls:** fixed checkpoint, roots, BN, allocation sampler except the stated
  stop/bound rule. Do not fix only failed samples or use a fallback until validity
  passes; preserve all samples with explicit deficits and completion reasons.
- **Changes/reuse:** new inference namespace/event trace and finite termination
  safeguard; current source explicitly bounds each community. Old artifacts serve
  as a baseline, never rewritten. No completion fix is implemented here.
- **Metrics/interpretation:** root/internal deficits, cap-hit rates, node/part-size
  W1, binary/weighted counts, triangles, MMD and runtime. Lower deficits with huge
  size growth is not automatic success. This changes scientific decoding behavior,
  unlike the archived root-type interface correction; no cost has been measured.

## 5. Resource expectations and team coordination

Main CPU measurements are6.47h summed update+validation intervals for270k updates,
and272.27s saved generation-function time for54 sets. They omit some startup,
serialization/analysis and interruption overhead and are not GPU benchmarks.
An FP32 Adam parameter-state rule of thumb is roughly16bytes/initialized parameter
for weights, gradients and two moments, excluding activations/buffers/workspaces.
At about2.0M parameters that is roughly32MB of persistent parameter-related storage,
**not** an estimate of total VRAM. GPS attention and sampled augmented graphs can
dominate memory; no GPU/VRAM model is assumed. Width128 counts are unmeasured.

Permutation and backbone work belongs to other teammates. A width comparison can
overlap a backbone-capacity study; sampling/order investigations can overlap a
permutation study. The inspected local history establishes Andrii's environment
commit but no completed teammate ablation matrices. Agree ownership, device/version,
cohort IDs, tensor-order audit, seed budget, primary metrics and artifact namespace
before implementing anything. Do not attribute unverified teammate work to Fatih.
The current project is complete; these are prioritized options for later research,
not prerequisites for reporting the existing results.
