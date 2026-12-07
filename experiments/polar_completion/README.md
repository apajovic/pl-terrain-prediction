# Polar completion: learning to extend a central radio-map prediction

This is an isolated experiment workstream. All new code, configuration, tests,
and generated artifacts stay in this directory. The existing predictor and its
training pipeline are unchanged. Existing polar convolution/residual/decoder
blocks are imported from `src\python\models\polar_transunet.py`.

**Setup and inspection do not train anything.** `proposed_config.json` contains
the authorized training protocol; results and checkpoints live under `artifacts`.

## The experiment

Train on the central 64-to-128 crop task; select checkpoints using that same task
on independent validation terrains. Freeze the selected checkpoint, then test
both 64-to-128 and 128-to-256 on independent test terrains. The transfer task is
not used for checkpoint selection. Split by the filename prefix before the
first underscore: all transmitters, rotations, and flips of a v3 terrain remain
together. A saved split manifest fingerprints and partitions the exact filenames.
Do not reuse this naming rule on another dataset without checking its semantics.

The first experiment uses **oracle inner path loss** to isolate whether extension
can be learned at all. It is not a result for the existing predictor. Repeat in
prediction-conditioned mode before claiming realistic usefulness. Any upstream
model producing those predictions must also respect the held-out terrain groups;
predictions from an upstream model trained on the test terrains are not a clean
end-to-end generalization test. Existing 256-trained checkpoints are not assumed
to produce valid predictions on smaller crops automatically.

## Geometry and units

The v3 Cartesian maps inspected during setup have variable native sizes (for
example, 253 and 241), while antenna masks are 256 square. Match the repository's
existing canonical-256 convention by performing **one explicit bilinear resize**
of terrain and targets. Antenna masks use nearest-neighbor resampling and must
contain exactly one transmitter pixel. Then take integer crops without resizing.
Padding outside the available map is marked invalid, not treated as known terrain.

This initially tests **canonical-pixel domain extension**, not validated extension
in meters. `pixel_spacing=1`, `coordinate_units=canonical_pixels`, and a fixed
distance normalization of 128 are explicit. If native physical spacing is known,
the data preparation must preserve it and the coordinates must be calibrated
before drawing physical-range conclusions. Do not silently label these pixels
as meters. Targets retain the fixed PNG/255 encoding; no per-crop min/max scaling.
`db_scale=null` deliberately suppresses dB metrics until the affine gain/path-loss
encoding is independently confirmed.

The initial task covers inscribed circular regions, not square corners. Radial
samples are 0, 1, ..., R, with the same spacing at both sizes: training uses 65
radial samples and transfer uses 129. The outer endpoint provides interpolation
support; metrics exclude r >= R. Angular samples stay at 256. At larger radii
this means larger arc spacing; it is another transfer limitation, not new labels.

## Model, conditioning, and scoring

Input channels are terrain, known path loss, known mask, fixed-scale radius,
signed distance beyond the known boundary, sin(angle), cos(angle), and available
terrain support. Inner path loss is masked **before** polar interpolation to
prevent outer labels leaking into the input. All terrain in the requested disk
is supplied; unknown path loss is not supplied.

The encoder has widths 32/64/128, two stride-2 stages, an outward shared GRU with
128 hidden features per angular ray, angular mixing, and a skip-connected decoder.
Convolutions wrap in angle, not radius. This is a one-shot conditional completion
network, not a strictly causal physical solver: convolutions can inspect terrain
ahead, and recurrence does not guarantee extrapolation to longer distances.
The inner polar prediction is copied exactly, and Cartesian reconstruction also
copies the available inner Cartesian prediction exactly.

Optimize radius-weighted, annulus-only smooth-L1 (beta 0.02), plus 0.5 times
Cartesian annulus MSE and 0.05 times radial/angular gradient L1. Gradients include
the periodic angular seam and the inner/outer radial boundary. Scores aggregate
squared error over valid outdoor Cartesian annulus pixels, not whole images or
an average of per-image RMSE. Four distance bands expose error growth outward.

Evaluation includes boundary-value continuation and an empirical per-ray
log-distance fit. The latter is a fitted target-unit baseline, not free-space
loss or a validated propagation model. Architecture ablations are configured
with `use_inner_prediction=false` and `use_radial_gru=false`; train each in a
separate run directory with the same split seed. The no-inner variant still
copies the known center in the output, but does not feed its values to the encoder.

## Commands from the repository root (PowerShell)

Use a PyTorch environment appropriate to the eventual training machine. The
local `.venv` is only an isolated CPU validation environment and is ignored by git.

```powershell
python -m venv experiments\polar_completion\.venv
& experiments\polar_completion\.venv\Scripts\python.exe -m pip install -r experiments\polar_completion\requirements.txt
& experiments\polar_completion\.venv\Scripts\python.exe -m unittest experiments.polar_completion.test_experiment -v
& experiments\polar_completion\.venv\Scripts\python.exe -m experiments.polar_completion.cli prepare
& experiments\polar_completion\.venv\Scripts\python.exe -m experiments.polar_completion.cli inspect --samples 2
```

The following commands are **for a later, approved training run**, not setup:

```powershell
python -m experiments.polar_completion.cli train
python -m experiments.polar_completion.cli train --resume
python -m experiments.polar_completion.cli evaluate --stage in-scale
python -m experiments.polar_completion.cli evaluate --stage transfer
```

Pass `--config <path>` before the subcommand for a different configuration.
The proposed run requests CUDA FP16; use CUDA-enabled PyTorch on that machine.
There is no silent CPU fallback. Training saves best/last checkpoints and
optimizer, scaler, RNG, configuration, history, and split state for resume.
Best-checkpoint selection uses validation Cartesian annulus RMSE only.
Evaluation requires the unchanged training configuration and manifest; it cannot
silently evaluate random weights or overwrite a saved held-out test result.

For realistic conditioning, set `conditioning=predictions`, provide a
`prediction_dir` and an explicit `transfer_prediction_dir`, and use a distinct
`run_name`. The former holds predictions made with the smaller known-region
context; the latter holds predictions made with the larger known-region context.
Supply one finite float `.npy`
array per filename stem, full canonical size and in the same fixed normalized
units as the targets. Only its known inner disk is read into the model. There is
no fallback to ground truth if a prediction is missing. Do not generate a
"small-crop" prediction using outer path-loss labels. This first workstream does
not implement deployment on unlabeled
1024 maps; that follows only if the held-out transfer hypothesis succeeds.

## Convergence-based first run

AdamW, learning rate 3e-4, weight decay 1e-4, batch 16, 3 warmup epochs,
gradient clip 1.0, FP16 on CUDA, four data workers, seed 42, and terrain-group
fractions 70/15/15. Train for at least 30 epochs, not exactly 30. Reduce learning
rate by 0.5 after five plateau epochs, down to 3e-6. Stop after 20 epochs without
an improvement of more than 1e-4 in normalized validation annulus RMSE, subject
to the minimum epoch count. The best actual validation score still selects the
checkpoint, even if its improvement is smaller than the stopping threshold.
The 200-epoch guard is not a convergence claim; `training_result.json` explicitly
distinguishes a validation plateau from guard exhaustion. Save and restore
scheduler, stopping counters, and successful/skipped AMP update counts.

Start with the oracle-conditioned radial-GRU model, then evaluate the frozen
128-to-256 transfer once. These are starting values, not tuned settings or a
promise of transfer accuracy.

## Completed oracle-conditioned run

The authorized run stopped on the validation-plateau criterion after **39 epochs**
(approximately **83 minutes** of training/validation, 95,666 successful updates,
40 explicitly logged AMP-overflow skips). The best validation checkpoint came
from epoch **19**, with normalized annulus RMSE **0.0411291**. Neither test task
participated in selecting that checkpoint.

Both evaluations used that exact frozen checkpoint on **7,568 images from 67
held-out terrain groups**. Errors below are normalized target-unit RMSE over
valid outdoor Cartesian annulus pixels, not calibrated dB.

| Method | In-scale 64-to-128 | Frozen transfer 128-to-256 |
|---|---:|---:|
| Polar completion | 0.0408120 | 0.1119751 |
| Boundary-value continuation | 0.2073944 | 0.1864375 |
| Empirical log-distance fit | 0.2985142 | 0.2460109 |

Transfer improved on boundary continuation by **39.94%**, but its error was
**2.74 times** the in-scale error and increased with distance beyond the known
boundary (quarter-band RMSE: 0.09595, 0.10643, 0.11450, 0.12218). This is evidence
of useful but degraded scale transfer in this oracle experiment. It does not
establish performance with an actual predictor's noisy center, physical-meter
extrapolation, square-corner coverage, or recursive extension to 1024.

All artifacts are saved under `artifacts\oracle-radial-gru-seed42`, including
`experiment_result.json`, per-task test reports, `history.json`, `best.pt`,
`last.pt`, training logs, exact source snapshots, and runtime/split manifests.
The WSL artifacts were copied back to this Windows workstream with per-file
SHA-256 verification. The best checkpoint SHA-256 is
`dcab7ca74c5ac87f6427abf81ded5d16ea5a9eee6cc5ac8a095755092b7d751c`.

## Three-slide visual presentation

Open `artifacts\oracle-radial-gru-seed42\presentation\index.html` in a browser.
It is a standalone HTML file with all 25 comparison panels embedded: architecture
on slide 1, measured setup/training curves/results on slide 2, and five held-out
128-to-256 example sets on slide 3. Arrow keys navigate, F toggles fullscreen,
and clicking an image enlarges it.

The examples are nearest the 10th/30th/50th/70th/90th per-image annulus-error
percentiles across all 7,568 held-out images, constrained to distinct terrains.
`presentation\examples.json` records exact ranks, filenames, masks, display
limits, and checkpoint provenance; `case-*.npz` preserves the underlying arrays.
Signal panels share a fixed encoded-gain scale of -162 to -75 dB. Error panels
show only the scored outer annulus, with a fixed 0-to-30 dB scale. Display
saturation does not alter metrics. Aggregate dB errors use `rmse_to_dB` from the
repository metrics module. The fresh GPU pass differs from the saved aggregate
by approximately 0.00104 dB; the recorded tolerance is 0.005 dB, below the deck's
0.01 dB display precision.

Regenerate comparisons in the existing CUDA/WSL environment with
`python -m experiments.polar_completion.build_deck`. After exporting the cases,
`python -m experiments.polar_completion.build_deck --render-only` rebuilds the HTML
locally without GPU inference or training. The template is `deck_template.html`;
focused tests are `python -m unittest experiments.polar_completion.test_deck`.

## Investigation of extrapolation improvements

`python -m experiments.polar_completion.diagnose_completion` runs frozen-weight
diagnostics in the existing CUDA environment. It uses all **9,416 validation
images**, not the test split, and writes
`artifacts\oracle-radial-gru-seed42\improvement_diagnostics\validation.json`.
It records checkpoint/source hashes, runtime, pixel-weighted signed errors,
distance/target-gain bands, and input-sensitivity probes. No optimizer or training
is involved; the original checkpoint and test reports remain unchanged.

| Frozen-checkpoint validation probe | Annulus RMSE (dB) | Mean gain error (dB) |
|---|---:|---:|
| Original 64-to-128 | 3.58 | -0.07 |
| Original 128-to-256 | 10.09 | +8.13 |
| Transfer output minus 20 log10(2) dB, no fitted parameter | 6.34 | +2.11 |
| Transfer with radius/distance input channels halved | 11.33 | +9.87 |
| Transfer with 512 instead of 256 angles | 10.30 | +8.67 |

Positive gain error means signal is predicted too strong. Transfer overpredicts
94.54% of scored pixels. Its error is already 7.18 dB in the first four pixels
outside the known disk, and grows from 8.43 to 11.00 dB across radial quarters.
Thus the failure is not only the accumulation of error far beyond the boundary.

The fixed 6.0206 dB subtraction reduces validation RMSE by **37.2%**. This is a
physics-motivated diagnostic, not proof of a free-space channel, a trained-model
improvement, or a deployable boundary-continuous correction. It operates only on
the scored outer prediction, and a blanket offset would introduce a boundary
step. Ground-truth mean-bias removal leaves 5.97 dB error; that number is an
**oracle diagnostic**, not an achievable calibrated score.

Adding 4.35 dB to supplied outdoor inner gain changes mean outer prediction by
only 0.49 dB at transfer (11.2% response), versus 0.69 dB in-scale. This is an
artificial sensitivity probe, not a physical counterfactual, but supports testing
stronger structural conditioning on the known center.

The target polar-to-Cartesian roundtrip error improves from 1.39 to 0.83 dB with
512 angles while model error worsens. Sampling is therefore not the leading
demonstrated bottleneck. Roundtrip error is not an attainable-error lower bound,
and this inference-only experiment does not rule out retraining at more angles.

Weak-signal outdoor pixels (normalized gain below 0.25) have 13.90 dB transfer
RMSE. Their fraction rises from 3.4% in the in-scale validation annulus to 21.9%
in the transfer annulus, another relevant distribution shift.

### Prioritized experiments, not yet trained

1. **Boundary-anchored distance-residual prediction.** Construct a robust anchor
   from valid known inner-ring gain, then predict an additive dB residual over
   `G_base(r, theta) = G_anchor(theta) - 20 log10(r / r_anchor)` in the unknown
   annulus. Guard the origin and use only available inner values for the anchor;
   buildings and missing support must not become zero-gain anchors. Condition
   on inner residuals relative to the same baseline rather than raw inner gain,
   so a gain-level change is carried explicitly through the baseline. Preserve
   the original center and train boundary consistency. The residual must remain
   free to represent diffraction, shadows, and local recovery: do not enforce
   monotonically falling gain. The distance ratio is dimensionless, but this
   prior still does not establish physical-meter calibration of the dataset.
2. **Remove spatially global normalization.** After the residual ablation, test
   per-polar-pixel, channel-only LayerNorm or RMSNorm instead of GroupNorm.
   Current GroupNorm pools over spatial extent, which changes at transfer;
   whether this causes the observed bias requires retraining to establish.
   `GroupNorm(1, C)` is not channel-only normalization.
3. **Make learned coordinates scale-relative.** Test `r / r_known` and
   `(r - r_known) / r_known`, with the explicit distance trend retained in the
   baseline. Do not merely rescale the current checkpoint's coordinates: that
   worsened the diagnostic above. Separately test multiple known radii/smaller
   tasks using only training terrain groups and outer radii no greater than 64.
4. **Mix angles inside the radial recurrence.** A circular angular ConvGRU can
   exchange neighboring-ray state at each outward step, unlike the current
   independent-ray GRU followed by angular mixing. Compare within a similar
   parameter budget; longer-sequence generalization remains a hypothesis.
5. **Align the loss with dB RMSE if weak shadows remain poor.** Test Cartesian
   MSE as the primary objective with smaller polar/gradient auxiliaries, rather
   than increasing network size first. Report weak-gain and distance-band errors
   alongside aggregate RMSE to detect regressions or overemphasis of rare cases.

Start with the residual-only change, then add normalization, relative coordinates,
and recurrent angular mixing one at a time. Keep split, convergence-based
schedule, and evaluation masks fixed. All new training labels must stay inside
the 64-to-128 task (or smaller subcases); training on 128-to-256 would change the
strict transfer hypothesis. Since existing test examples have already been
inspected, do not call that test set untouched evidence for future revisions.
Repeat with leakage-safe upstream predictions before claiming end-to-end utility.

Research grounding: [ITU-R P.525](https://www.itu.int/rec/R-REC-P.525/en)
motivates the analytical distance term;
[Group Normalization](https://arxiv.org/abs/1803.08494) defines its spatial
statistics; [Chu et al.](https://arxiv.org/abs/2112.04491) investigate local/global
operation mismatch in image restoration; and
[ConvLSTM](https://arxiv.org/abs/1506.04214) motivates spatial recurrent state
mixing. These sources motivate ablations, not demonstrated radio-map transfer
gains for this experiment.

## Authorized cumulative improvement suite

Run `python -m experiments.polar_completion.run_improvements` in the existing
CUDA environment. The suite uses separate `oracle-v2-01-...` through
`oracle-v2-05-...` artifact directories. It does not resume or modify the original
run. The five cumulative changes are distance-residual prediction, channel-only
LayerNorm, relative coordinates, circular angular ConvGRU, then MSE-primary loss.
The original model constructor and default loss remain backward compatible.

The anchor averages the nearest four usable known outdoor radial samples per
ray after removing the analytical distance trend. Missing angular anchors are
circularly interpolated and smoothed over three angles. Samples inside buildings,
unavailable terrain, the origin, and unknown gain are excluded. An image with no
usable anchor raises an explicit error. The residual head starts at zero, making
its initial prediction exactly the analytical baseline. Known center gain is
copied as before; no output clipping or enforced monotonicity is introduced.
Only observed outdoor gain enters residual conditioning: building-coded zeros
are excluded so they cannot leak the absolute anchor level back into the CNN.
The initial interrupted smoke run is archived with a
`-superseded-conditioning-fix` suffix and is not included in the comparison.

The ConvGRU uses depthwise circular angular mixing followed by pointwise gates,
adding only 1,024 parameters (approximately 0.34%) to the 303,513-parameter model.
The loss-only final ablation uses Cartesian MSE + 0.1 polar smooth-L1 + 0.01
gradient L1. Earlier ablations retain the original loss. All five retain AdamW,
LR 3e-4, weight decay 1e-4, batch 16, seed 42, three warmup epochs, minimum 30
epochs, LR plateau patience five, and early-stop patience 20, with the original
200-epoch guard. Each is initialized independently, not fine-tuned from the
previous ablation. Training/selection still use only 64-to-128; transfer is
evaluated using the frozen selected checkpoint after convergence.

Before training, the runner verifies original-checkpoint compatibility, both CUDA
forward/backward sizes for every architecture, identical terrain-group splits,
and usable anchors across all training/validation scenes. Each run snapshots its
source and exact configuration, saves resumable optimizer/scaler/convergence
state, and evaluates both held-out scales plus the analytical baseline alone.
Reports include signed gain error and weak-gain/distance bands. A failed stage
stops the suite explicitly; epoch-guard exhaustion is not reported as convergence.

`artifacts\improvement-suite\status.json` records suite progress;
`comparison.json` accumulates the original and completed ablation scores.
Re-running the same command resumes saved work without overwriting held-out
reports. Pass `--mirror-root <Windows experiment directory>` from WSL to copy and
hash-verify each epoch's artifacts back to Windows. Focused validation is:

```powershell
python -m unittest experiments.polar_completion.test_experiment experiments.polar_completion.test_improvements experiments.polar_completion.test_deck -v
```

### Completed improvement-suite results

All five runs reached validation convergence (201 epochs in total, approximately
12.1 hours of training/validation). Each selected checkpoint was frozen before
both test evaluations on the original 7,568 images from 67 terrain groups.
The suite completed successfully; every mirrored artifact hash and both
evaluation checkpoint hashes were verified. The original baseline checkpoint
remains unchanged. The superseded conditioning smoke run is excluded.

These are cumulative ablations, each initialized independently with seed 42:

| Model | Epochs / best epoch | 64-to-128 RMSE (dB) | 128-to-256 RMSE (dB) |
|---|---:|---:|---:|
| Original direct prediction | 39 / 19 | 3.55 | 9.74 |
| Distance-residual prediction | 42 / 22 | 4.38 | 5.73 |
| + channel-only LayerNorm | 33 / 13 | 4.35 | 5.73 |
| + relative coordinates | 37 / 17 | 4.42 | 6.25 |
| + circular angular ConvGRU | 41 / 28 | 4.35 | 6.03 |
| + MSE-primary loss | 48 / 28 | 4.23 | 6.14 |

**The distance-residual representation is the demonstrated transfer improvement.**
Its 5.7304 dB transfer error is 41.2% below the original 9.7418 dB, with mean gain
error -0.18 dB. The normalization variant scores 5.7267 dB (mean error -0.42 dB),
but its 0.0037 dB advantage is too small to treat as established superiority from
one seed. The analytical anchor baseline alone scores 12.69 dB in-scale and
13.25 dB at transfer: the learned residual is essential, not just a free-space
formula replacing the original model.

**The tradeoff is worse in-scale accuracy.** Residual-only error increases from
3.55 to 4.38 dB (23.4%). Even the best new in-scale model, MSE-primary at 4.23 dB,
does not match the original. Relative coordinates, ConvGRU, and MSE-primary did
not improve transfer beyond the first two variants in this cumulative sequence;
this does not establish that they are ineffective in every isolated combination.
MSE-primary has the best in-scale validation score among these variants, which
also shows that optimizing the original in-scale selection criterion does not
necessarily choose the best observed transfer architecture.

Prefer residual-only as the simplest demonstrated extrapolation candidate; retain
the original model for the original crop task rather than replacing it globally.
Treat LayerNorm as a near-tied candidate requiring repeated seeds, not a proven
additional gain. No claim is made for noisy upstream conditioning or 1024 maps,
and these comparisons do not constitute a fresh untouched-test confirmation.

Exact scores, radial/weak-gain breakdowns, convergence state, configuration, source
snapshots, and checkpoint hashes are preserved in each run directory and
`artifacts\improvement-suite\comparison.json`. The implementation passed all 34
focused/regression tests before the completed GPU runs.
