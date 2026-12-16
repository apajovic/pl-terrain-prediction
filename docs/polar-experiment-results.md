# Polar Experiment Results

This document is the durable phase-by-phase record for
`docs/polar-experiment-roadmap.md`. Generated metrics, checkpoints, and verbose
logs remain under `output/`.

## Presentation refresh and half-dB accuracy (November 6, 2026)

Slide 1 now places all six features in a single left-hand column, with an
expanded architecture and parallel bottleneck on the right. The attention
explanation covers 3,072 tokens, periodic positions, four heads, feed-forward
expansion, and grid reconstruction before concatenation with ASPP and identity.

`docs/polar-transformer-results.html` now uses a light theme, natural slide
titles, feature-level research references, a parallel-context architecture
diagram, and a four-panel mask illustration from an actual evaluated scene.
The display labels the 5,624-image reconstructed split "test set"; footnotes
retain its historical split, augmentation overlap, and Transformer-training
overlap limitations. This naming does not establish an independent test set.

All four checkpoints were re-evaluated on the same images to measure the
percentage of shared outdoor-circle pixels with absolute error at most
0.5 dB. Existing RMSE values and contributing-pixel counts were reproduced.

| Model | Within 0.5 dB | Mean inference ms/image | Mean training s/update |
|---|---:|---:|---|
| RadioUNet | 30.329933% | 1.662137 | 0.309269 |
| PMNet v3 | 44.461659% | 3.557177 | 1.065276 |
| Legacy Mamba | 48.401307% | 11.017730 | 1.804934 |
| Final polar Transformer | 53.646592% | 16.894785 | 1.454823 |

Inference timing was measured on an RTX 3090 with FP16 AMP and actual batch
sizes of 32 / 24 / 4 / 2 for RadioUNet / PMNet / Mamba / Transformer,
using CUDA synchronization. The first batch was excluded as warm-up; data
loading, device transfers, and metric calculation were not timed. Only the
polar model's timing includes float32 Cartesian reconstruction. These are
batched per-image averages, not single-image request latency or a common-batch
comparison. This corrects the earlier inaccurate uniform-batch-4 label.

Training timings are means of **10 successful optimizer updates per model**,
after two excluded warm-up updates, on the same RTX 3090. Every model uses
microbatch 2 with accumulation 16 (effective batch 32), FP16 AMP, fresh AdamW
(LR 1e-5, weight decay 5e-5), gradient clipping at 1, and the same FP32
outdoor-circle Cartesian MSE. Forward, reconstruction, loss, backward,
clipping, optimizer/scaler steps, and gradient reset are timed with CUDA
synchronization. The same 32 real scenes reside on GPU; loading, transfers,
validation, and saving are excluded. These are controlled compute benchmarks,
not historical average training runtimes or the models' original objectives.
Disposable model copies were updated; all four saved checkpoint hashes were
verified unchanged. Per-update durations, losses, hardware and hashes are in
`output/report-original-10percent-20261105/training-benchmark.json`.
The finite benchmark is implemented in
`src/python/benchmark_report_training.py`.

Updated metrics and timing provenance are in
`output/report-original-10percent-20261105/comparison.json` and `timing.json`.
`mask-application.png` uses the exact tensor-resized building mask and circle
definition from evaluation; excluded pixels do not enter the error denominator.

## Report revised to original Cartesian 10% (November 5, 2026)

The HTML now reports only the complete original Cartesian 10% validation
split: 5,624 of 56,248 sorted filenames, reconstructed with seed 42.
All four models were freshly evaluated on those exact filenames with the
same outdoor-circle mask (207,450,524 contributing pixels). The polar
loader was aligned by filename rather than independently split.

| Model | RMSE dB | MAE dB | P95 absolute error dB |
|---|---:|---:|---:|
| RadioUNet | 2.737976 | 1.754 | 5.882 |
| PMNet v3 | 2.068381 | 1.236 | 4.409 |
| Legacy Mamba | 1.620096 | 1.011 | 3.478 |
| Final polar Transformer | 1.434571 | 0.855 | 3.055 |

This replaces the previous 8,437/6,413-image tables in the presentation,
not the historical artifacts or chronology below. Three image triplets
were regenerated from this split. Data are under
`output/report-original-10percent-20261105/`; presentation remains
`docs/polar-transformer-results.html`.

The original Cartesian 10% split is not the Transformer's held-out split:
some evaluated images may have been used for its training. Augmentation
preceded splitting for all models, and raw historical checkpoints lack
membership metadata. The HTML retains these caveats and does not claim
this is an independent generalization ranking.

## Four-checkpoint report evaluation (November 5, 2026)

Status: Complete. Presentation: `docs/polar-transformer-results.html`.

All four checkpoints were strictly loaded and evaluated on the same 8,437
validation images, with identical outdoor-circle targets and masks. The
6,413-image comparison holdout is reported separately. Model inference uses
FP16 AMP, reconstruction/errors float32, and pooled sums float64; predictions
are not clipped or per-image normalized for metrics.

| Model | Parameters | Full-validation RMSE dB | Holdout RMSE dB | Holdout MAE dB | Holdout P95 absolute error dB | Holdout within 2 dB |
|---|---:|---:|---:|---:|---:|---:|
| RadioUNet | 13,272,747 | 2.077043 | 2.066317 | 1.338866 | 4.358188 | 78.05% |
| PMNet v3 | 33,340,353 | 1.443986 | 1.434778 | 0.884006 | 3.000273 | 88.28% |
| Legacy Mamba | 3,152,481 | 1.544116 | 1.535323 | 0.962868 | 3.298062 | 85.64% |
| Fine-tuned polar Transformer | 4,020,741 | 1.466440 | 1.459962 | 0.866020 | 3.105023 | 87.90% |

PMNet has the lowest RMSE; the Transformer has the lowest MAE. The latter
improves holdout RMSE over Mamba by approximately 4.9%, with about 8.3 times
fewer parameters than PMNet. This comparison uses the final Transformer
checkpoint selected at fine-tuning update 4,750, not the original
pre-fine-tuning Transformer or a blend.

**Historical-split investigation:** the old PMNet 240-image all-pixel result
was reproduced at 1.975652 dB (saved value 1.975674). On those same images
the current outdoor-circle metric is 2.129454 dB, so masking does not explain
the new aggregate's improvement. FP16 versus FP32 changes that result by
only 0.000082 dB. The old uint8 postprocessing branch also reproduces the
approximately 6.27 dB score; negative predictions are cast to uint8 without
clipping, corrupting that postprocessed metric.

Of the new report's 8,437 images, 846 overlap the reconstructed old Cartesian
10% validation split. PMNet scores 2.108030 dB on that overlap and 1.350382
dB on the remaining 7,591 images. Mamba scores 1.650478 versus 1.531866,
and the final Transformer 1.500622 versus 1.462600, respectively. All use
the same outdoor-circle masks and pooled pixel weighting. This raises a
serious historical train/validation overlap concern and means the aggregate
PMNet ranking must not be interpreted as a generalization ranking. The
raw checkpoint lacks membership metadata, so this is evidence of split
sensitivity, not proof of its exact training membership.

Diagnostics are saved as `pmnet-historical-metric-diagnostic.json` and
`pmnet-historical-split-overlap.json` in the report output directory.

RadioUNet uses the Cartesian no-unwrapping checkpoint and configured
`firstU` output; the raw checkpoint does not identify a training phase.
PMNet uses the two-channel Cartesian baseline checkpoint, with buildings
and transmitter position as inputs via `pmnetv3-baseline-centered.json`.
Its original baseline config references v4, whereas this evaluation uses
centered v3 images; domain transfer may affect its result. These are local
checkpoint comparisons, not reproductions of published benchmarks.

The report's three image triplets show ground truth, Mamba, and the final
Transformer. Samples are the first three comparison-holdout images in the
reference order with distinct source-map prefixes, selected before
inference. Every panel uses the same fixed normalized-gain scale [0,1];
buildings are gray and outside-circle pixels dark. Sample identities and
per-image errors are retained.

Raw results, per-image metrics, resolved model configs, nine PNGs, and source
snapshots are under `output/report-comparison-20261105/`. The HTML embeds all
nine images and requires no network connection. It supports arrow-key and
button navigation and landscape print-to-PDF.

All historical validation-reuse, map-overlap and unknown legacy-checkpoint
training-membership caveats still apply. The small Mamba score difference
from earlier runs is below 0.0002 dB; this report uses freshly matched
inference settings and batch size four for all models.

## Objective-aligned improvement experiments (November 3, 2026)

Status: Diagnostics and all three bounded fine-tuning trials complete.
These experiments use only the shared outdoor-circle metric.

The original 8,437-image validation set was deterministically partitioned by
source-map filename prefix into 2,024 tuning and 6,413 comparison-holdout
images. This keeps related validation crops together for these experiments;
it does not remove original train/validation map overlap. Both partitions
have already influenced historical checkpoint selection and are not untouched
test sets.

### Complementary checkpoint predictions

A single convex blend coefficient was selected analytically by minimizing
pooled squared error on tuning pixels, then applied unchanged to holdout
pixels. The selected prediction is
`0.511421792 * legacy_mamba + 0.488578208 * medium_transformer`.

| Partition | Legacy Mamba RMSE dB | Transformer RMSE dB | Selected blend RMSE dB |
|---|---:|---:|---:|
| Tuning, 2,024 images | 1.572844 | 1.587795 | 1.407141 |
| Comparison holdout, 6,413 images | 1.535441 | 1.562106 | 1.378455 |

This demonstrates a sub-1.4 result for a two-model ensemble on the comparison
holdout, not a sub-1.4 standalone Transformer or an untouched-test claim.
Across all 8,437 images the same fixed blend scores 1.385245 dB; that
aggregate includes the tuning images. The derived aggregate is recorded in
`ensemble-validation-summary.json`, with normalized and dB units explicit.

### Representation and preprocessing diagnostics

On all 8,437 images, reconstructing the stored polar target gives
0.943232 dB RMSE. Direct float32 tensor Cartesian-to-polar-to-Cartesian
sampling gives 0.535916 dB. The stored-target discrepancy is particularly
large in the 112-128 pixel band: 1.661932 dB, versus Transformer prediction
error 1.778696 dB and Mamba error 1.535260 dB. The Transformer is better
than Mamba in every 16-pixel band between radii 16 and 112.

Freely optimizing a separate 256x768 polar tensor for each of 64 tuning
targets for 100 Adam updates reduces reconstruction error from 0.548629
to 0.001527 dB. This target-fitting diagnostic is not model training or a
generalization result; it shows that these targets can be represented much
more accurately than a simple round-trip. Neither diagnostic establishes
a rigorous irreducible error floor.

### Bounded fine-tuning protocol

`src/python/run_polar_improvement.py` launches three independent trials from
the preserved 202,000-step best Transformer weights: Cartesian-only MSE,
Cartesian MSE plus 0.1 polar MSE, and the original objective as a control.
Each gets at most 1,000 successful optimizer updates at LR 1e-5, with the
same effective batch size 32 and freshly initialized AdamW state. This is
new-objective fine-tuning, not restoration of the old optimizer trajectory.

Reconstruction and all loss calculations use float32; model execution uses
FP16 AMP. Checkpoints are selected on tuning pixels every 250 updates,
including the unmodified baseline as an eligible best checkpoint. The
comparison holdout is evaluated only after each trial's checkpoint has been
selected. New checkpoints include optimizer, scheduler, scaler, RNG,
loader-generator state and protocol identity, and resume under the same
command. Validation boundaries restart the shuffled loader, so resume is
consistent with this runner rather than promising arbitrary mid-epoch
sample replay. Old model files and the old restart supervisor are untouched.

All three trials completed 1,000 updates on November 3. Live status checked
November 4 confirmed normal completion and no active training process.

| Objective | Best tuning RMSE dB | Comparison-holdout RMSE dB |
|---|---:|---:|
| Cartesian MSE only | 1.498042 | 1.471034 |
| Cartesian MSE + 0.1 polar MSE | 1.502476 | 1.475592 |
| Original objective control | 1.585062 | 1.559135 |

On the same comparison holdout the unmodified Transformer scores 1.562106
dB and legacy Mamba scores 1.535441 dB. Cartesian-only fine-tuning therefore
beats both on this partition. These are comparison-holdout scores, not
full-8,437-image or untouched-test results. The 1,000-update budget was
reached; convergence has not been established.

### Cartesian-only continuation (November 4, 2026)

The winning Cartesian-only trial was resumed from its 1,000-update
`last.pt` into the separate runtime output
`output/polar-cartesian-continuation-20261104/`. The completed three-trial
artifacts remain unchanged. CPU restoration verified exact model, AdamW,
scheduler and scaler state; the runner restores all saved RNG states and
training history. The new checkpoint records the predecessor protocol and
checkpoint hashes and uses the same model/data source snapshot.

The continuation is capped at 5,000 total fine-tuning updates (at most
4,000 additional updates). It starts at the saved LR 1e-5, validates on the
same 2,024 tuning images every 250 updates, halves LR after four consecutive
non-improving checks down to 2e-6, and stops after eight consecutive
non-improving checks. These counters and LR are checkpointed for resume.
The best checkpoint remains eligible from the initial trial, so an
unsuccessful continuation cannot replace it with a worse selected model.
The 6,413-image comparison holdout is evaluated only after training stops
and tuning has selected the checkpoint. The historic validation-reuse
caveat still applies.

Status at launch: running from update 1,000, with preserved tuning RMSE
1.498042 dB; the previous selected checkpoint scored 1.471034 dB on the
comparison holdout. No additional holdout improvement is claimed yet.

Artifacts are in `output/polar-improvement-20261103/`: `protocol.json`,
`diagnostics.json`, `status.json`, `training.log`, the frozen runner, and
per-trial `config.json`, `best.pth`, `last.pt`, and `result.json`. Training
artifacts live in the Debian runtime; diagnostic JSONs are also copied into
the Windows checkout. Re-running the frozen runner with the same arguments
resumes incomplete trials and skips completed ones.

## Baseline module experiment

Status: Complete.

The initial seven-combination experiment used 2,048 samples, eight epochs,
batch size 8, seed 42, a shared decoder and objective, and no distillation.

| Rank | Combination | Parameters | Best masked Cartesian MSE | Seconds/epoch |
|---:|---|---:|---:|---:|
| 1 | Dilated + Axial Mamba | 1.343M | 0.003346932 | 23.35 |
| 2 | Dilated + ASPP + Axial Mamba | 1.787M | 0.003437771 | 23.87 |
| 3 | Dilated + ASPP + Transformer | 1.689M | 0.003476169 | 19.57 |
| 4 | Dilated + Transformer | - | 0.003871457 | - |
| 5 | Dilated + Polar ASPP | - | 0.004105383 | - |
| 6 | Dilated encoder | - | 0.004198963 | - |
| 7 | Residual baseline | - | 0.005067527 | - |

The axial Mamba result was 3.72% lower in MSE than ASPP + Transformer, but only
approximately 1.9% lower in RMSE. The Transformer was faster and continued to
improve through epoch eight, while Mamba peaked at epoch seven. Both therefore
remain finalists.

## Phase 0: experiment infrastructure

Status: Implementation complete; training experiments not started.

### Implementation results

- Added configurable `data.polar_height` and `data.polar_width`.
- Added independent `data.cartesian_height` and `data.cartesian_width`.
- Added reusable rectangular transforms.
- Added exact global masked Cartesian validation aggregation.
- Added optimizer-step warm-up/cosine schedules, optimizer-step budgets, and
  checkpointed global optimizer steps.
- Added individual geometry-aware loss components.
- Added configurable stacked axial Mamba blocks.
- Added stable resolution/seed experiment run IDs and a two-finalist,
  eight-run resolution-screen configuration.

### Validation results

Validated on October 16, 2026 against repository revision
`7d9d730c1fbb710fe13b918d57e29ce27de68a6f` plus the current uncommitted
experiment changes.

- Three Phase 0 infrastructure tests passed.
- Three initial transform-floor helper tests passed.
- ASPP + Transformer produced a 1x1x256x512 output from a 1x1x256x512 input
  on CUDA in 1.025 seconds, with approximately 153.6 MiB peak allocated memory.
- Two stacked axial Mamba blocks produced a 1x1x128x256 output from a matching
  rectangular input in 0.404 seconds, with approximately 52.1 MiB peak
  allocated memory.
- The resolution matrix expands to eight unique runs, all with effective batch
  size 32.
- Python compilation passed.
- Repository-wide `git diff --check` remains blocked by pre-existing trailing
  whitespace in `AML/yaml_configs/train_transunet_warmup.yaml`.

### Decision

The infrastructure is sufficient for transform-floor measurement and
resolution screening. No model training was started during validation.

## Phase 1: dataset-level transformation floor

Status: Complete.

### Measurements

The fixed validation split contains 8,437 of 56,248 images, selected with seed
42 and validation fraction 0.15. All resolutions used the same 311,725,884
valid circular, non-building pixels.

| Resolution | Global MSE | RMSE | Mean image MSE | P95 image MSE | Reduction vs 256x256 |
|---|---:|---:|---:|---:|---:|
| 256x256 | 0.0002234760 | 0.0149491 | 0.0002336272 | 0.0004122165 | - |
| 256x512 | 0.0000678808 | 0.0082390 | 0.0000709187 | 0.0001242747 | 69.63% |
| 256x768 | 0.0000379450 | 0.0061600 | 0.0000396379 | 0.0000695560 | 83.02% |
| 256x896 | 0.0000317834 | 0.0056377 | 0.0000331979 | 0.0000579620 | 85.78% |
| 512x512 | 0.0000588205 | 0.0076695 | 0.0000614552 | 0.0001075932 | 73.68% |
| 512x896 | 0.0000218986 | 0.0046796 | 0.0000228721 | 0.0000400410 | 90.20% |

The first full-run attempt was stopped before processing because the configured
polar targets are 256x256, not 896x896. A repository audit confirmed there is
no complete native high-resolution polar dataset. The corrected benchmark
therefore generated polar tensors from canonical Cartesian targets at every
candidate resolution.

Artifacts:

- `/home/apajovic/pl-terrain-prediction/output/polar-transform-floor-cartesian/results.json`
- `/home/apajovic/pl-terrain-prediction/output/polar-transform-floor-cartesian/results.csv`

### Decision

Angular-first scaling is decisively more efficient:

- 256x768 improves MSE by 44.10% over 256x512.
- 256x896 improves MSE by another 16.24% over 256x768.
- 512x512 improves only 13.35% over 256x512 despite doubling the radial size.
- 256x896 has fewer polar pixels and substantially lower error than 512x512.

Phase 2 will therefore screen 256x256, 256x512, 256x768, and 256x896.
512x512 is removed from the immediate model-training matrix. The 512x896
result establishes a lower transform floor but is deferred because it doubles
the input pixels for a 31.10% transform-only improvement over 256x896.

## Phase 1B: high-resolution dataset regeneration

Status: Complete.

`preprocess.py` was updated to preserve arbitrary radial x angular output
sizes, skip already-complete files, replace outputs atomically, select nearest
or linear interpolation, and expose reliable CLI dimensions and worker
controls.

Six datasets were generated from the Cartesian originals:

| Dataset | Files | Size |
|---|---:|---:|
| Building 256x512 | 56,248 | 257,173,379 bytes |
| Gain 256x512 | 56,248 | 2,179,361,829 bytes |
| Building 256x768 | 56,248 | 325,434,613 bytes |
| Gain 256x768 | 56,248 | 2,952,643,309 bytes |
| Building 256x896 | 56,248 | 347,056,339 bytes |
| Gain 256x896 | 56,248 | 3,289,391,123 bytes |

Every directory has the complete expected filename set, zero unreadable files,
and zero incorrect dimensions. All eight Phase 2 runs resolve to existing
input and target directories with 56,248 samples.

Binary building inputs were generated with nearest interpolation. Initial
nearest gain targets reconstructed poorly and nearly plateaued after 768
angles, so gain targets were regenerated with linear interpolation. On the
same 100 deterministic validation samples, linear interpolation improved
masked reconstruction MSE by 54.85% at 256x512, 59.44% at 256x768, and 60.93%
at 256x896.

Final sampled target reconstruction:

| Resolution | Masked MSE | RMSE | P95 image MSE |
|---|---:|---:|---:|
| 256x512 | 0.0001409385 | 0.0118718 | 0.0002281737 |
| 256x768 | 0.0001171884 | 0.0108254 | 0.0001894697 |
| 256x896 | 0.0001134844 | 0.0106529 | 0.0001829457 |

Generation logs are stored under
`/home/apajovic/pl-terrain-prediction/output/polar-preprocess/`.

## Phase 2: resolution and architecture screening

Status: Complete.

### Round 1

The matrix ran both finalists at 256x256, 256x512, 256x768, and 256x896, with
seed 42, 1,000 optimizer steps, validation every 250 steps, and effective
batch size 32. Each run used its matching verified dataset. All eight
checkpoints and result files were produced; no run failed.

| Architecture | Resolution | Parameters | Best masked Cartesian MSE | Elapsed (s) |
|---|---:|---:|---:|---:|
| Axial Mamba | 256x256 | 1.343M | 0.0037105143 | 619.1 |
| Axial Mamba | 256x512 | 1.343M | 0.0029049417 | 1171.1 |
| Axial Mamba | 256x768 | 1.343M | 0.0027727282 | 1632.4 |
| Axial Mamba | 256x896 | 1.343M | **0.0027446112** | 1857.7 |
| ASPP + Transformer | 256x256 | 1.689M | 0.0037699364 | 527.0 |
| ASPP + Transformer | 256x512 | 1.689M | 0.0031140135 | 1103.3 |
| ASPP + Transformer | 256x768 | 1.689M | 0.0029483962 | 1956.1 |
| ASPP + Transformer | 256x896 | 1.689M | 0.0029267201 | 2131.5 |

At every tested resolution, axial Mamba achieved lower masked Cartesian MSE
than ASPP + Transformer. At 256x896, Mamba was about 6.22% lower in MSE and
12.8% faster. Both families benefited strongly from angular resolution:
MSE improved approximately 26.0% for Mamba and 22.4% for ASPP + Transformer
from 256x256 to 256x896.

The 256x768 to 256x896 gain was much smaller: about 1.01% for Mamba and 0.73%
for ASPP + Transformer, while runtime increased. This is a promising accuracy
frontier rather than a final resolution decision; repeat the top resolutions
across seeds and a longer optimizer-step budget before selecting the full-run
configuration.

Artifacts:

- `/home/apajovic/pl-terrain-prediction/output/polar-hybrid-resolution-screen/summary.json`
- `/home/apajovic/pl-terrain-prediction/output/polar-hybrid-resolution-screen/summary.csv`
- `/home/apajovic/pl-terrain-prediction/output/polar-hybrid-resolution-screen/best_config.json`
- Per-run `result.json`, `best.pth`, and `last.pt` files are under the same
  output directory.

### Round 2

Retest 256x768 and 256x896 for both families with seeds 42, 1337, and 2026 for
3,000 optimizer steps. The eight-run screen used one seed and 1,000 steps, so
it is not sufficient to estimate seed variance or convergence.

### Decision

Pending.

## Phase 3: family-specific tuning

Status: Stacked-Mamba control implemented; tuning pending Phase 2.

### Focused Transformer scaling comparison

Status: Complete on October 19, 2026; checked on October 20, 2026.

Instead of repeating the resolution screen over more seeds, the next experiment
tests whether modest Transformer scaling closes the gap to the existing
256x768 axial Mamba reference (masked Cartesian MSE 0.0027727282).

Config: `configs/polar-transformer-scaling.json`.

| Variant | Encoder widths | Transformer layers | MLP ratio | Parameters |
|---|---|---:|---:|---:|
| Independent initialization | 32,64,128,192 | 2 | 2 | 1,688,913 |
| Deeper bottleneck | 32,64,128,192 | 4 | 3 | 2,578,641 |
| Medium width | 40,80,160,240 | 4 | 3 | 4,020,741 |

All three use independent Xavier initialization of attention and feed-forward
weights, with zero biases and standard LayerNorm initialization. This changes
both the initialization distribution and the identical initial weights of the
cloned encoder layers. The first variant is therefore an initialization
control, not a pure test of layer decorrelation.

The option `model.params.transformer_independent_init` defaults to false for
historical configuration compatibility. No existing checkpoints are modified.

Controls: 256x768 regenerated inputs and linear gain targets, seed 42, 1,000
optimizer updates, validation every 250 updates, micro-batch 2, accumulation
16, effective batch 32, learning rate 0.0004, warm-up 125 updates, unchanged
geometry-aware losses, and no distillation. Each variant has its own resumable
output directory under `output/polar-transformer-scaling/`.

All three runs completed 1,000 optimizer updates with saved `best.pth`,
`last.pt`, and `result.json` files and no reported run errors. No experiment
process was running when checked on October 20.

| Variant | Best/final Cartesian MSE | Elapsed (minutes) | MSE increase vs original Transformer |
|---|---:|---:|---:|
| Independent initialization | 0.0030657163 | 32.52 | 3.98% |
| Deeper bottleneck | 0.0032272060 | 35.07 | 9.46% |
| Medium width | 0.0030927923 | 43.82 | 4.90% |

References at 256x768: original Transformer MSE 0.0029483962 and axial Mamba
MSE 0.0027727282. Total measured run time was approximately 111.4 minutes.
The last checkpoint was written October 19 at 10:59 UTC.

Neither the new initialization nor the tested scaling gave the Transformer
an edge at this budget. All variants improved at each recorded validation,
so these results do not establish their fully converged ranking. The scaling
variants also change initialization, and only one seed was tested; therefore
the result is not evidence that Transformer scaling is generally harmful.
Retain the original initialization as the reference rather than adopting the
new initialization by default.

Artifacts: `output/polar-transformer-scaling/summary.json`, `summary.csv`,
`best_config.json`, per-run checkpoints/results, and `training.log` in the
WSL repository. The generated best config is best only among these three
new variants, not better than the earlier Transformer or Mamba reference.

Validation:

- Eleven focused unit tests passed, including distinct/deterministic layer
  initialization, legacy initialization compatibility, and rectangular
  forward/backward behavior.
- All three full-size AMP micro-batches passed a finite-gradient check with a
  smoke-test scaler of 1.0; the default larger scaler initially overflowed on
  some synthetic inputs. Production training retains adaptive GradScaler,
  which skips overflowed updates and counts only completed optimizer updates.
- Peak reserved memory was approximately 2,806 MiB, 2,916 MiB, and 3,656 MiB,
  respectively, on the 24 GiB RTX 3090.
- All configured dataset directories exist.

No attention token reduction or new fusion architecture is introduced in
this comparison. Model size and time will be reported alongside accuracy:
outperforming the small Mamba with a larger model is not an equal-size win.

### Extended training for the larger Transformers

Status: Complete on October 20, 2026; checked on October 21, 2026.

The 1,000-update screen is not a convergence test for the larger models. The
deeper and medium-width variants are therefore continued from their `last.pt`
checkpoints to 5,000 total optimizer updates (4,000 additional updates each).
The independent-initialization small control remains at 1,000 updates.

Original summary, config, log, best weights, last checkpoints, and result files
were copied into `output/polar-transformer-scaling/screen-1000/` and
SHA-256-verified before continuing. Existing backups are not overwritten.

Both models retain their weights, AdamW optimizer moments, AMP scaler, global
optimizer step, and best validation score. The cosine horizon is explicitly
extended from 1,000 to 5,000 updates. At resumed step 1,000 the learning rate
is restored from the old floor of 0.00002 to 0.00037057436697889663, decaying
to 0.00002 by step 5,000 without repeating warm-up. This schedule change is
not equivalent to uninterrupted training on a predeclared 5,000-update
schedule and should be reported when comparing results.

Resolution, data split, loss, seed, micro-batch, and effective batch remain
unchanged. Validation/checkpoint cadence remains every 250 updates.

Launch configuration: `configs/polar-transformer-scaling.json` with
`--only aspp_transformer_deeper aspp_transformer_medium`.

The runner now checks the requested budget before skipping completed results
and refuses to extend a completed run whose resume checkpoint is missing.
Twelve focused tests passed; CPU checkpoint loading confirmed step 1,000 and
retained best scores for both models.

Both variants completed 5,000 optimizer updates without reported errors.
Their best and final Cartesian scores are identical; both achieved their
lowest recorded validation error at update 5,000. No training process remained
active when checked on October 21.

| Model | Parameters | Best/final masked Cartesian MSE | Improvement vs its 1,000-step score | Total time | Extension time |
|---|---:|---:|---:|---:|---:|
| Deeper | 2,578,641 | 0.0019414704 | 39.84% | 2h 57m | 2h 22m |
| Medium width | 4,020,741 | **0.0018867163** | 39.00% | 3h 40m | 2h 56m |

The deeper run completed at 17:07 and the medium run at 20:03 on October 20,
2026 (UTC+02:00). Total time includes the initial 1,000-step screen;
extension time is the difference from the archived initial result.

The medium variant's MSE is about 2.82% lower than the deeper variant's.
Relative to the original 1,000-step Transformer result, the two extended
models are 34.15% and 36.01% lower in MSE. Relative to the 1,000-step Mamba
result, they are 29.98% and 31.95% lower.

These reference comparisons are not compute- or step-matched: Mamba and the
original Transformer received 1,000 updates, while the extended models received
5,000 and a stretched schedule. The results confirm that the short screen
underestimated the larger models, not that Transformer architecture is
intrinsically superior to Mamba.

All best weights, full-state last checkpoints, per-run results, and updated
summary files are saved under `output/polar-transformer-scaling/`. Detailed
continuation progress is in `training-extended-5000.log`.

### Axial Mamba

Pending.

### Full medium-width Transformer versus RadioMamba

Status: Running; launched on October 21, 2026.

The user selected RadioMamba on the same 256x768 polar images, rather than a
Cartesian-input baseline. This is a controlled comparison of two polar-input
systems on this repository's data, not reproduction of the paper's published
RadioMapSeer numbers.

#### Verified upstream implementation

Repository: `UNIC-Lab/RadioMamba`.

Verified revision: `04e5bd683d2f1ed4ebfcdba8e0dd4bdcdac3e2e2`.

Upstream `src/model.py` SHA-256:
`ffb398e0f30584a2f4be2fef22820b4c8752f892a49d0a94b7857b210528dbea`.

AST comparison, excluding docstrings, confirmed exact matches for all four
core classes in the local `models/mamba.py`: `ResidualConvBlock`,
`SS2D_Mamba`, `MambaConvBlock`, and `RadioMambaNet`. Therefore the earlier
claim that our older local RadioMamba was merely an unverified approximation
was incorrect. The previously tested polar axial hybrid remains a different,
project-specific architecture.

The factory now forwards the full RadioMamba constructor configuration instead
of silently ignoring widths, depths, and state size. Historical default
constructor values are preserved when these parameters are absent.

The upstream no-cars configuration selects widths [48,96,192,384], depths
[2,3,4,2], state size 32, convolution width 4, and expansion 2. Those values
are used without modifying the internal model. Actual instantiated parameter
counts are 8,603,473 for one input channel and 8,604,337 for three channels;
the upstream configuration's descriptive 8.97M label is not used as a measured
parameter count.

The upstream MIT notice is retained in `docs/licenses/RadioMamba-LICENSE.txt`.

#### Full-training protocol

Config: `configs/polar-radiomamba-comparison.json`.

Runner: `src/python/run_polar_radiomamba_comparison.py`.

| Property | Medium-width Transformer | RadioMamba |
|---|---|---|
| Parameters | 4,020,741 | 8,603,473 |
| Input | 1-channel 256x768 polar buildings | Same |
| Target | Regenerated linear 256x768 polar gain | Same |
| Initialization | Fresh independent Transformer layers | Fresh upstream initialization |
| Micro-batch / accumulation | 2 / 16 | 2 / 16 |
| Effective batch | 32 | 32 |
| Optimizer | AdamW, LR 0.0004, weight decay 0.00005 | Same |
| Objective | Existing polar/radial/L1/gradient/Cartesian loss | Same |
| Validation | 8,437 images, seed-42 image split | Same exact filenames |
| Validation and checkpoint cadence | 1,000 successful optimizer updates | Same |
| LR adaptation | Halve LR after 5 plateau checks, floor 0.000002 | Same |
| Early stopping | 15 checks without a new best Cartesian MSE | Same |
| Safety cap | 100,000 updates | Same |

Both full runs start fresh; no existing pilot checkpoints or results are
overwritten. The 5,000-update medium Transformer remains a separately
documented pilot. RadioMamba receives the same single building channel as the
Transformer, rather than the authors' three-channel Cartesian input. Its
original convolutions and flattened bidirectional scans are not replaced by
polar-aware layers. This input adaptation, the common geometry loss, and the
common optimizer schedule differ from the authors' complete training protocol.

The random training-data generator is independent of model initialization so
that architecture-specific random-number consumption does not determine sample
order. Both validation filename lists are hashed and checked for equality.

Checkpoint resume retains weights, optimizer, plateau scheduler, AMP scaler,
global optimizer step, early-stopping counter, history, Torch/CUDA RNG state,
and training-loader generator state. A synthetic interrupted run reproduced
the uninterrupted training history. Sixteen focused tests passed.

The primary final metric is globally aggregated masked Cartesian MSE at the
best checkpoint. Final reporting also includes Cartesian RMSE, mean/p95
per-image MSE, polar MSE, model inference time, training time, and peak memory.
Final wrapping/metric accumulation uses float32 predictions and float64 sums.
Validation selects checkpoints and is not an untouched test set.

The existing split is image-level and may place related transmitter crops or
augmentations of a map on both sides. This limitation is shared by both
models; these numbers must not be presented as a map-held-out generalization
benchmark.

#### Feasibility and runtime

Both RadioMamba synthetic micro-batches produced finite gradients. At
micro-batch 2 it reserved approximately 9.68 GiB on the 24 GiB RTX 3090;
steady forward/backward time was approximately 0.57-0.66 seconds per
micro-batch before data loading and validation.

With accumulation 16, RadioMamba's 100,000-update cap could require roughly
11-12 days before validation and I/O overhead; early stopping may finish much
sooner. The Transformer is faster but is also a potentially multi-day full
run. A capped run that is still improving is not claimed to be converged.

Runs are sequential to avoid GPU contention: medium Transformer first,
RadioMamba second. Outputs are isolated under
`/home/apajovic/pl-terrain-prediction/output/polar-radiomamba-comparison/`.

#### Launch record

A Linux-local source snapshot, protocol config, license, and SHA-256 source
manifest were saved under the output directory. Training does not depend on
subsequent edits to the Windows checkout.

The medium Transformer started successfully with 4,020,741 parameters at
step 0/100,000, no prior checkpoint, and 56,248 dataset samples. Python and
GPU compute activity were verified. Its validation filename hash is:
`c064006528b85c0962555de456d9521816a317d8d5937194485688af3e52ff67`.

Command, from `/home/apajovic/pl-terrain-prediction`:

```bash
.venv-polar-mamba-t210/bin/python -u \
  output/polar-radiomamba-comparison/source/run_polar_radiomamba_comparison.py \
  --config output/polar-radiomamba-comparison/protocol.json
```

The same command resumes safely after interruption and skips completed runs.
The launch logs are appended to
`output/polar-radiomamba-comparison/training.log`. Each model writes
`result.json`, `config.json`, `best.pth`, and `last.pt` in its own subdirectory.
The comparison summary is updated after each model completes.

### ASPP and Transformer

Pending.

### Decision

Pending.

## Phase 4: parameter scaling

Status: Matched Transformer training launched October 23, 2026, after the
medium Transformer completed; RadioMamba follows it. The double-size run is
gated on the first three results.

### Measurements

Two wider ASPP + Transformer models retain four Transformer layers, four heads,
MLP ratio 3, independent initialization, encoder depths `[1,1,2,2]`, dilation
rates `[1,1,2,4]`, and dropout 0.05. Widths were measured on CPU rather than
benchmarking concurrently with the running GPU job.

| Model | Encoder widths | Parameters | Relative to RadioMamba |
|---|---|---:|---:|
| Medium Transformer, already running | `[40,80,160,240]` | 4,020,741 | 0.4673x |
| Published-config RadioMamba, original queue | `[48,96,192,384]` | 8,603,473 | 1.0000x |
| Matched Transformer | `[56,112,224,352]` | 8,526,493 | 0.9911x |
| Double Transformer | `[80,160,320,496]` | 16,958,521 | 1.9711x |

The added models are 0.895% below the one-times parameter target and 1.444%
below the two-times target. This is capacity matching, not FLOP or time matching.
Both widths and bottleneck capacity increase; depth stays fixed to limit the
number of experimental variables.

`configs/polar-transformer-full-scales.json` uses the exact same data, split,
seed, optimizer, loss, batch size 2 with accumulation 16, validation interval
1,000, plateau scheduling, early stopping, and 100,000-update cap as
`configs/polar-radiomamba-comparison.json`. All models start fresh. The cap is a
safety limit, not a guarantee of convergence: a run still improving at the cap
must be reported as capped rather than converged.

The additional models have a separate output root,
`output/polar-transformer-full-scales`, and an independently copied source and
protocol snapshot. The active original snapshot and protocol must not be
edited: signatures include the whole config, so appending runs there would
invalidate its resume checks.

`src/python/queue_polar_comparison.py` waits for both original results to be
complete and their original Linux process to exit. A Linux pidfd pins the
process identity while waiting, avoiding PID-reuse mistakes. It polls every
300 seconds, writes `queue.json`, and performs no CUDA model construction
while waiting. If the predecessor exits with an incomplete run, the queue
records failure and raises instead of silently competing for the GPU.
Restart the predecessor using its original command, then restart this queue
with the predecessor's new PID. Completed queued models are skipped and
interrupted models restore their full checkpoint state.

The queue checks matching protocols and original result signatures. Each new
model also checks its validation filename hash against the predecessor before
allocating its CUDA model or training. Dedicated GPU feasibility tests for the
larger models are deferred to their actual training start to avoid affecting
the active run; an allocation/training failure is explicit, not a silent batch
size or protocol change.

Targeted checks cover exact model sizes, protocol equality, interrupted resume,
validation-split rejection, waiting until process exit, failed predecessors,
queue restart, and explicit training failure.

### Full-scale queue launch

The queue launched successfully on October 21, 2026 as Linux PID 912, in
attached shell `queue-full-scales`. The original comparison process, PID 476,
remained active and was the only GPU compute process. The initial queue state
was `waiting` for `medium_transformer` and `radiomamba`, with no CUDA
allocation by the queue.

The Linux-local snapshot contains 36 Python files, the protocol, retained
license, and a manifest; all 38 recorded file hashes were verified. Protocol
SHA-256: `dbc3bf5757f96ad79ff1ec605757e762fb98a9c20a7dfee9fa257f955ee7146b`.
The original protocol remained unchanged at
`9987880af9332044f502d5b369369863f4994c6a053640d553c8ec23789e1dda`.

From `/home/apajovic/pl-terrain-prediction`, the launch command was:

```bash
.venv-polar-mamba-t210/bin/python -u \
  output/polar-transformer-full-scales/source/queue_polar_comparison.py \
  --config output/polar-transformer-full-scales/protocol.json \
  --after-config output/polar-radiomamba-comparison/protocol.json \
  --after-pid 476 --poll-seconds 300 \
  >> output/polar-transformer-full-scales/training.log 2>&1
```

Use the verified predecessor PID when restarting, rather than blindly reusing
476. If the predecessor has already completed and exited, its now-missing PID
is accepted only after all its result signatures and completion states pass.
If its PID has been reused, select the actual predecessor process instead.
The queue is attached to the CLI session, not detached, and does not guarantee
survival after CLI shutdown. After an interruption, restart the appropriate
command; do not launch another queue while the existing one is alive.
`queue.json` records the waiting, running, complete, or failed state.
Per-model checkpoints and results live in `matched_transformer/` and
`double_transformer/` under the new output root. No full-scale quality results
exist at this launch.

### Reordered sequence (October 23, 2026)

The medium Transformer completed 100,000 updates. Its final validation history
was not monotonic, but it was still trending down near the cap: validation MSE
fell from `0.000430938` at step 91,000 to `0.000411296` at step 100,000. Under
the project conversion `sqrt(MSE) * 87`, these are 1.806 dB and 1.764 dB,
respectively. The best checkpoint's final globally aggregated masked
Cartesian MSE is `0.000394597` (1.728 dB).

At the user's request, the original sequential comparison was interrupted
when RadioMamba had initialized but completed zero optimizer updates and had
no checkpoint. The medium Transformer's `best.pth` and `last.pt` remain intact;
the RadioMamba run remains safely restartable at step zero. The prior waiting
queue is marked superseded. Its immutable protocol and the original comparison
snapshot were not modified.

The replacement sequence is:

1. Medium Transformer — completed.
2. Matched Transformer — active.
3. RadioMamba — resumes from step zero after the matched run.
4. Double Transformer — train only if both Transformer variants have worse
   best masked Cartesian MSE than RadioMamba on the shared validation split.

The gate follows the user's choice to use RadioMamba as the quality baseline.
If either Transformer is no worse than RadioMamba, the double-size model is
skipped. MSE comparisons use the final masked Cartesian metric; displayed dB
converts it via `sqrt(MSE) * 87`, matching `src/python/metrics.py`.

The sequence controller is `src/python/run_polar_comparison_sequence.py` and
has a separate Linux-local snapshot under
`output/polar-sequential-comparison`. It initially started in attached shell
`sequence-controller` with `running_matched_transformer`, then stopped after
the matched model reached 85,000 updates. Its `last.pt` and `best.pth` were
intact. On October 26, the controller resumed in attached shell `340` (PID
346) from 85,000 updates, later reaching the fresh 90,000-step checkpoint.

The user approved tuning RadioMamba's LR separately to reduce its long
training time. A replacement controller,
`src/python/run_polar_mamba_lr_pilot_sequence.py`, was snapshotted in
`output/polar-mamba-lr-sequence`. The existing controller was interrupted at
the 90,000 matched checkpoint. The checkpoint and result both verified step
90,000. The checkpoint watcher timed out waiting for process exit after
SIGINT; the training process then exited, and a separate check confirmed no
training/controller process remained before the replacement launch.

The new attached controller is shell `546`, PID 3579, and resumes matched
training from step 90,000. The selected RadioMamba LR pilot will run after
matched completes and before full RadioMamba:

- Test LR `0.0004` (baseline), `0.0006`, `0.0008`, `0.0012`, `0.0016`,
  and `0.0024`. The last three rates were added at the user's request on
  October 26 before the pilot began.
- Train each candidate for 200 optimizer updates from the same seed and
  initial model/data order, then evaluate on the shared validation split.
- Select the highest LR with finite losses, train loss no more than 25% above
  the baseline pilot, and masked Cartesian MSE no more than 10% above baseline.
- Run full RadioMamba at the selected rate; retain all other training
  settings, including effective batch size and stopping protocol.

This is a short screening rule, not a claim of an optimal LR or a guarantee of
faster convergence. It uses the same validation set later used for comparison,
so treat it as model-selection data rather than an independent test. Pilot
artifacts are stored under `output/polar-mamba-lr-pilot/`; selected rate and
candidate outcomes are written to `lr-selection.json`. The full RadioMamba
result remains in its original output directory. If the selected rate differs
from the old step-zero attempt, that attempt's result/config are archived
before the tuned full run starts.

The existing MLflow watcher continues to read the original RadioMamba output
directory and will therefore record the tuned full run's validation metrics.
An expanded pilot entrypoint is staged under
`output/polar-mamba-lr-expanded`, preserving the previous immutable snapshot.
Attached shell `582` (handoff PID 3974 at launch) waits for a checkpoint beyond
step 90,000, verifies it, stops only the original controller via a pinned Linux
pidfd, then resumes matched training through the expanded entrypoint. At
launch it was waiting; the pilot and any higher-LR training had not started.
Do not start another sequence while the controller or handoff shell is alive.
All six candidates use 200 updates each (1,200 pilot updates total) and the
same initial seed and data ordering. Larger LR is a screening hypothesis,
not evidence of faster full convergence; the pilot selection tolerances remain
unchanged.

Targeted sequence tests verify the ordering, the quality gate, shared
validation split, and matching training protocol. The four sequence-specific
tests passed.

### Decision

Train in the reordered sequence above. Do not run competing full-training
processes on the single RTX 3090. The matched Transformer, RadioMamba, and
conditional double-size run remain in progress or pending; final comparative
metrics are not yet available.

### RadioMamba recovery and GPU availability (October 28, 2026)

The matched Transformer completed its 100,000-update budget. Final
best-checkpoint masked Cartesian MSE was approximately `0.000355940`
(1.6414 dB using `sqrt(MSE) * 87`), versus medium's `0.000394597`
(1.7282 dB). Both were capped, not confirmed converged.

The LR pilot selected `0.0016` under its highest-acceptable-rate rule, but
full RadioMamba subsequently failed with nonfinite validation MSE after its
9,000-step checkpoint. This demonstrates that passing the 200-update screen
did not establish long-run stability. The 9,000-step checkpoint had finite
model parameters and optimizer moments; its best MSE was `0.0008651404`
(2.559 dB).

At the user's restart request, recovery artifacts were created separately in
`output/polar-radiomamba-recovery-9000`, leaving the original run intact.
Model, optimizer moments, scheduler counters, scaler, RNG, loader order,
history, and step 9,000 were retained. Current optimizer/scheduler LR was
explicitly reduced from `0.0016` to `0.0008`, and configuration signatures
were migrated with recorded provenance in `recovery-manifest.json`.
Finite AMP predictions were verified on four validation samples before
resuming. The training history spans both LRs; this is a recovery continuation,
not a fresh constant-`0.0008` experiment.

The recovery launched in attached shell `671`, Linux PID 9162 at launch,
with GPU utilization verified at 100%. Its log is
`output/polar-radiomamba-recovery-9000/training.log`. It retains the conditional
double-Transformer decision after RadioMamba completes. Do not restart the
old expanded controller concurrently. The existing MLflow result watcher
still targets the original RadioMamba result path, so it does not reflect
this recovery output automatically.

Windows enumerates two physical RTX 3090s, but one reports
`Status=Error`, `ConfigManagerErrorCode=22`. Windows NVIDIA tools, WSL NVIDIA
tools, and PyTorch expose only one CUDA GPU. `src/python/ddp_utils.py`
initializes distributed ranks and selects devices; it cannot make an
unavailable device visible. No driver/device changes or DDP launch were
attempted. Recovery therefore runs on the one available GPU.

### RadioMamba throughput continuation (October 29, 2026; cancelled)

The recovery reached 18,000 saved updates at LR `0.0008`, best validation MSE
`0.00057815085`. Its recorded elapsed time was 179,350.6 seconds (including
the inherited 9,000-step run), or approximately 9.96 seconds per update.
The medium and matched Transformers averaged 1.58 and 2.13 seconds per
update respectively, including validation. These are run-wide timings,
not isolated kernel comparisons.

The user approved throughput optimizations without increasing LR or reducing
the effective batch size of 32. Shared training-loop metrics now accumulate
detached float64 scalars on-device instead of calling `.item()` per
microbatch/component. Exact Cartesian validation wraps each prediction once
and no longer calculates a discarded duplicate batch loss. Generic losses
retain their mean-of-batches convention; Cartesian evaluation retains its
global valid-pixel weighting. `training.val_batch_size` independently controls
validation batching, defaulting to the training batch size, including under
DDP.

An isolated continuation is prepared under
`output/polar-radiomamba-throughput-20261029`. Its controller waits for the
next completed save (19,000 updates), verifies checkpoint/result agreement,
and only then stops the original process by exact PID/start identity.
No training work since the 18,000-step save is intentionally discarded.
Benchmarks must run after the old GPU process exits, not concurrently with
training. They compare original and optimized batch 2, optimized batch 4
with accumulation 8, and validation batches 2, 4, and 8. Batch 4 is selected
only with at least 3% measured training improvement and sufficient memory
headroom. Validation batching must pass finite-metric and batch-partition
equivalence checks. Measured speedups are pending, not assumed.

The migrated checkpoint preserves model/Adam state, scheduler, scaler, RNG,
loader state, history, and LR `0.0008`, with explicit new configuration
signatures and provenance. Increasing the training microbatch changes
BatchNorm statistics even though the effective batch remains 32; this is a
documented continuation, not an identical training trajectory. Original
recovery artifacts and historical comparison configs remain unchanged.
The conditional double-Transformer gate is retained.

Runtime artifacts are `throughput-status.json`, `benchmarks.json`,
`throughput-manifest.json`, `controller.log`, and `training.log` in the
continuation root. Session-local preparation, migration verification,
benchmarking, and launch helpers are copied into that isolated snapshot;
they are not additional repository training entry points.

The user cancelled RadioMamba and the throughput handoff before the
19,000-step boundary. All recovery workers, controller, and handoff watcher
were stopped; the last saved checkpoint remains at 18,000. No throughput
benchmark, migration, or optimized training was run. Do not restart these
controllers or the conditional double-Transformer gate.

### Medium Transformer continuation to plateau (October 29, 2026)

The user selected the medium (4,020,741-parameter) Transformer for further
training. Its 100,000-update checkpoint had no consecutive non-improving
checks and LR `0.0004`, so reaching that budget did not establish convergence.

`configs/polar-medium-transformer-continuation.json` preserves the original
model, data, loss, batch size, LR, validation cadence, and plateau-scheduler
settings. `comparison.max_optimizer_steps: null` removes the artificial
step cap; training ends after 15 consecutive validation checks (one check
per 1,000 successful optimizer updates) without a new best masked Cartesian
MSE. LR halves after five plateau checks, down to `0.000002`. A new best
resets early-stopping patience. This is validation-based stopping, not a
claim that the training weights or test error mathematically converged.

The isolated runtime output is `output/polar-medium-transformer-continuation`;
the original completed comparison is retained. Model, Adam moments,
scheduler, scaler, global step, RNG, loader order, elapsed time, best weights,
and history are migrated from the 100,000-step checkpoint with explicit
configuration signatures and provenance in `continuation-manifest.json`.
The original immutable training/model source is retained; only the comparison
runner gains uncapped training and validation-hash verification.
There is no Mamba or conditional double-model launch in this continuation.

### Matched full validation and deliberate stop (November 3, 2026)

The medium Transformer was deliberately stopped at the user's request after
the 211,000-step save, with nine non-improving validation checks and LR
`0.00000625`. Its best training-validation MSE was `0.0003439967541` at
202,000 steps. The automatic-restart supervisor was stopped first; the
15-check early-stopping criterion was not reached. Original best and latest
checkpoints remain intact and can be resumed if explicitly requested.

The legacy Cartesian Mamba checkpoint (3,152,481 parameters) and the best
medium Transformer checkpoint were then evaluated over the exact same 8,437
images. The reference polar validation filenames were mapped to Cartesian
names explicitly, rather than independently splitting the differently sorted
Cartesian directory. The reference split hash is
`c064006528b85c0962555de456d9521816a317d8d5937194485688af3e52ff67`.

Both use AMP FP16 model inference, float32 prediction errors (and wrapping
for the polar model), and float64 error accumulation. Direct Cartesian
Mamba receives no unwrapping, wrapping, clipping, or per-image normalization.

| Model / evaluation region | Valid pixels | MSE | RMSE in dB |
|---|---:|---:|---:|
| Legacy Mamba, entire Cartesian image | 552,927,232 | 0.0002544421563 | 1.387758 |
| Legacy Mamba, outdoor pixels | 400,242,207 | 0.0003158328326 | 1.546137 |
| Legacy Mamba, outdoor circular mask | 311,725,884 | 0.0003150089561 | 1.544119 |
| Best medium Transformer, same outdoor circular mask | 311,725,884 | 0.0003249018205 | 1.568178 |

The Transformer final-checkpoint score differs from the training-validation
score because the final evaluator wraps float32 predictions, whereas the
training validator wraps the mixed-precision model output directly. Use
the final-evaluation values above for this matched comparison.

The legacy Mamba is approximately 1.5% lower in masked RMSE, not the larger
gap suggested by comparing its historical 60-image all-pixel result against
the current Transformer validation metric. Its full-split all-pixel score is
below 1.4 dB, but its outdoor-circular score is not. These remain image-level
validation results; related map crops/augmentations can cross the split and
legacy checkpoint training membership is unknown.

Runtime artifacts are under
`output/legacy-mamba-matched-validation-20261103`: `legacy-mamba.json`,
`medium-transformer.json`, `comparison.json`, `legacy-config.json`,
`validation-filenames.json`, and `status.json`. The legacy checkpoint SHA-256
is `e13f2074665c2a18d6dcc4c78ee6209b73e1c968b65126501fbcffe211ca32cb`.
No model was trained during evaluation.

## Phase 5: multiscale high-resolution hybrid

Status: Pending.

### Measurements

Pending.

### Decision

Pending.

## Phase 6: full-data finalist training

Status: Pending.

### Measurements

Pending.

### Decision

Pending.

## Phase 7: loss and distillation refinement

Status: Pending.

### Measurements

Pending.

### Final decision

Pending.
