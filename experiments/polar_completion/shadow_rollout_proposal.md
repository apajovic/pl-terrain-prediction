# Proposal: multi-step polar prediction with the existing path-loss target

**Date:** 2026-12-07

**Status:** seed-42 pilots completed; frozen failure analysis added 2026-12-08.

**Revision:** architecture-first experiment; supersedes the excess-loss-target draft.

**Workstream:** `experiments\polar_completion\pathloss_rollout`.

**Filename:** retained for continuity; this version does not train a shadow target.

## 1. Goal and hypothesis

Train a terrain-to-radio-map network using **the existing normalized radio-map
target, unchanged**, and test whether a multi-shot architecture improves
geographic-extent generalization. Do not subtract free-space loss, construct a
shadow target, apply an analytical attenuation correction, or add a physical
baseline back to the output in this first experiment.

Use a shared model repeatedly over radial bands in polar coordinates. A larger
geographic extent should require more steps, not a larger fixed-image network.
The primary model must work **without ground-truth inner signal values**. An
optional signal-conditioned variant will bridge to our existing experiments.

The hypothesis is that learning a reusable terrain-dependent propagation state
and explicitly training prediction feedback will generalize better to longer
radial sequences than decoding the whole output in one shot. The network must
learn both ordinary distance attenuation and obstacle-dependent effects.

The controlled comparison changes the inference architecture, not the target,
loss, training extent, conditioning, or data masks between paired models.

This proposal does **not** assume:

- That keeping the original target eliminates physical-distance dependence.
- That accepting an arbitrary image shape guarantees accurate extrapolation.
- That training on 128-pixel crops establishes accuracy on 1024-pixel maps.
- That predictions should decrease monotonically along every ray.
- That a 1024 image covers more ground rather than the same ground more finely.

## 2. Starting evidence

Existing experiments train on central 64-to-128 completion and evaluate the
frozen checkpoint on 128-to-256, with unchanged canonical-pixel spacing.

| Existing model | 64-to-128 RMSE | 128-to-256 RMSE |
|---|---:|---:|
| Direct gain prediction | 3.55 dB | 9.74 dB |
| Boundary-anchored residual | 4.38 dB | 5.73 dB |
| Residual + channel-only normalization | 4.35 dB | 5.73 dB |

The residual representation improved transfer by approximately 41%, at the cost
of worse in-scale accuracy. Normalization was effectively tied at this seed.
Those models receive oracle inner gain. Their analytical baseline is anchored
to that observed gain, **not** a verified absolute free-space map.

The proposed target is the same encoded map used by the existing experiment.
The new model does not use the inner-gain anchor or residual output head of R1.
Existing oracle results remain useful references, not a matched-information
comparison with a terrain-only model. A newly trained, matched one-shot control
is necessary to attribute any improvement to multi-shot architecture.

## 3. Target definition and prerequisites

### 3.1 Preserve the current target exactly

```text
y_target = existing gainMap PNG / 255
y_predicted_band = shared_band_network(terrain, geometry, state, feedback)
y_predicted_map = assemble_predicted_bands()
RMSE_dB = 87 * RMSE(y_predicted_map, y_target)
```

The repository often calls this path-loss prediction, but the current labels
use a gain-style encoding: larger normalized values mean stronger signal.
Preserve that convention; do not silently replace it with positive physical
path loss. Float32 loading does not change the target or recover information
lost in the source PNG.

There is no target subtraction or output add-back. Predictions are scored
without output clipping; clipped visualization or diagnostic scores must be
separately labeled. Do not normalize individual images, bands, or radii.

### 3.2 Initial checks versus deployment metadata

Before training, verify the existing pairing, encoding, transmitter positions,
masks and crop geometry. Reuse the current canonical-pixel convention so this
architecture experiment does not depend on first reconstructing an absolute
free-space baseline. Record the following metadata and any unknowns:

| Quantity | Required evidence |
|---|---|
| Pixel spacing and extent | Canonical/native dimensions and resampling; physical x/y spacing if known |
| Frequency | Dataset frequency if verified; otherwise explicitly unknown |
| Antenna geometry | Transmitter location and height; receiver-height convention |
| Gain/power convention | Whether labels include antenna gains and transmitter power |
| Label encoding | Affine conversion, clipping thresholds, nodata and building values |
| Terrain values | Physical elevation/height conversion, or an explicitly documented proxy |

The legacy simulator's 700 MHz and 50 m spacing must not be silently assigned
to `data\v3` or the eventual 1024 data. Existing preparation resizes variable
native maps to canonical 256. Record that convention rather than presenting
canonical pixels as verified meters.

The current display convention is `G_dB = -162 + 87 * normalized_gain`.
`src\python\metrics.py` verifies the 87 dB error scale, but that function alone
does not establish the provenance of the absolute offset or label semantics.

Unknown physical metadata does not block the within-dataset, canonical-pixel
architecture experiment if its existing input/target contracts are valid. It
does block claims of calibrated physical-range or cross-frequency deployment.
An unresolved target encoding or mask mismatch must be resolved before training.

### 3.3 Labels, storage and masks

- Read the existing paired PNGs with the same one-time canonical preparation
  used by the completion experiment. No new simulation or target regeneration.
- An optional float32 cache must reproduce those normalized arrays exactly,
  with source hashes and masks. It is not a new physical-label dataset.
- Exclude building/nodata labels using explicit masks; zero intensity alone is
  not sufficient to distinguish a building from a weak valid signal.
- Preserve the existing valid-outdoor scoring/training mask, including valid
  values at the encoded signal floor. Report endpoint saturation separately;
  do not change the primary mask by excluding censored values in this run.
- Mask the origin from full-disk supervision/scoring as in the preceding draft;
  retain its existing encoding for display. No zero-distance FSPL calculation.
- Labels at a clipped floor cannot establish accurate physical loss below that
  floor. Include weak-signal and saturation diagnostics so this limitation is
  not hidden by apparently low error at larger radii.

### 3.4 Pros and cons of retaining the existing target

| Advantages | Limitations and consequences |
|---|---|
| Isolates multi-shot inference without a target transformation | Must learn smooth distance attenuation as well as obstacle effects |
| Reuses labels, encoding, masks and established dB metrics | Retains quantization, clipping and any existing label bias |
| Avoids imposing an incorrectly calibrated analytical baseline | The network has no analytical guarantee for unseen distances |
| Does not require verified frequency/gains to build new targets | Missing physical metadata still limits transfer to different real-world conditions |
| Provides a direct prediction of the map needed downstream | Feedback errors can accumulate over many bands; recurrent state can drift |
| Makes a later target ablation interpretable | A failure cannot establish that excess-loss prediction would also fail |

**Important distinction:** free-space loss at deployment can differ because
frequency, physical distance, pixel spacing or antenna conventions differ. With
correct metadata, an analytical baseline can account for known changes; that
could help rather than hurt transfer. Keeping the original target instead asks
the network to handle those changes, which it cannot be assumed to do without
appropriate training variation or conditioning. Deferring subtraction is a
choice to isolate architecture and avoid unverified assumptions, not evidence
that the raw target is inherently more invariant.

## 4. Data geometry and split

Reuse the exact terrain-group manifest: 39,264 training images / 317 terrain
groups; 9,416 validation images / 67 groups; 7,568 test images / 67 groups.
All transmitter positions and augmentations of a terrain stay together.

The strict experiment uses labels only inside the central **128-side crop**
(radius 64 canonical pixels). Smaller subcases may be used, but no training
target or auxiliary target may extend beyond radius 64. Geometry conversion
must preserve pixel spacing; nested crops are not resized.

Use 256 angular samples initially and one radial sample per canonical pixel.
Evaluate valid outdoor pixels inside the inscribed disk; square corners and
unavailable source coverage remain outside the claim. Record coordinate units
explicitly; add verified physical coordinate maps only when available.

Primary comparisons hold the angular count fixed to isolate radial extension.
A separately reported sampling experiment uses 512 angles at radius 128 to
approximately preserve the training outer-ring arc spacing. Do not select the
better angular grid after looking at test scores. At radius 512, comparable arc
spacing would require about 2048 angles, not the current 256; this is a future
deployment consideration, not an already validated configuration.

## 5. Architecture: shared polar-band propagation

### 5.1 Data flow

```text
terrain + validity + global radius in the current coordinate convention
                         |
               overlapping polar bands
                         |
        local terrain encoder (shared across bands)
                         |
previous predicted map values + angular recurrent state
                         |
          circular angular recurrent state update
                         |
                encoded radio-map band decoder
                         |
           predicted band + state for next step
                         |
              assemble the predicted radio map directly
```

There is no ground-truth signal input in the primary terrain-only model.
The initial recurrent state and previous-output buffer are zero with explicit
availability masks; zero must not be presented as an observed signal value.

### 5.2 Proposed modules and dimensions

| Component | Initial specification |
|---|---|
| Predicted core per step | 8 radial rows x 256 angles |
| Terrain halo | 4 preceding + 4 following rows; 16 terrain rows total |
| Encoder | Circular angular / nonperiodic radial convolutions; widths 32 and 64 |
| Downsampling | Angular axis by 2; retain radial positions within the band |
| State | 64 channels x 128 angular positions; carried across every band |
| Recurrent update | Depthwise angular convolution + pointwise GRU gates |
| Feedback | Last 4 predicted map rows and their valid-outdoor availability mask |
| Decoder | Local terrain skips + updated state + radial-position features |
| Normalization | Per-position, channel-only LayerNorm; no spatial GroupNorm |
| Output | Existing normalized map values for the 8-row core; no analytical correction |
| Capacity target | Approximately 0.3-0.6 million parameters; report actual count |

State and decoder weights are shared at every radius. A band step summarizes
earlier terrain in its hidden state, not just its previous loss estimate.
The state must be expressive enough to retain obstruction location and height,
because diffraction downstream depends on where an obstruction occurred.
Flatten the eight encoded core rows into channels and project them to a
64-channel angular sequence for the GRU input, preserving within-band row
ordering. Broadcast the updated state over the decoder's eight core rows and
combine it with local encoder skips. Halo rows provide context, not additional
state-advancement steps.

Predict each band's **absolute encoded map values**, not attenuation increments
accumulated from the preceding band. Local signal recovery is allowed. No fixed
learned full-image positional embedding or flattened full-image layer is
permitted. Do not add a free-space prior, inner-gain baseline, or forced radial
decay to the output in the initial run.

The terrain halo may look ahead, because full terrain is assumed available.
It may never access unknown signal targets. In strict training, terrain beyond
the training crop is masked unavailable as well, so enlarged-terrain exposure
is not introduced accidentally. Output cores do not overlap; halos provide
context, and the loss explicitly checks errors at core boundaries.

### 5.3 Global distance and polar features

Retain the current terrain encoding, validity, global radius scaled by the
fixed value 128, and sin/cos angle features in both matched models. Coordinates
are canonical pixels initially. Provide sample spacing and angular arc spacing
`r * delta_theta` consistently to both models if used; never label these as
meters without calibration. The conditioned arm additionally has its known mask
and distance from the known boundary. Do not reset global radius to zero at the
start of a band or normalize it by the requested output extent.

Longer inference reaches radius values outside the training range. This remains
an extrapolation problem even though each local band has a fixed shape.
Log-radius encodings, removal of angle features, relative coordinates and new
physical conditioning are deferred ablations, not changes made only to C1.
If verified frequency or antenna metadata are later introduced, supply them
to both matched models. A constant training frequency does not support a claim
of frequency generalization just because frequency is an input.

### 5.4 Relationship to retraining the original network

The target remains compatible with existing one-shot predictors. Reusing the
target does not make the original TransUNet size-independent: that implementation
has fixed-grid learned positional embeddings.

The proposed rollout network reuses the polar convolution/encoder-decoder design
but replaces full-map decoding with shared band inference. Fixed-shape local
windows avoid requiring the original transformer to accept an ever-longer grid.

## 6. Training protocol and parameters

### 6.1 Rollout and supervision

For the primary model, process terrain outward from the transmitter and supervise
all valid outdoor pixels at `0 < r < 64`. No inner signal map is supplied
as input. There are eight 8-row cores over the training radial extent; endpoint
samples needed for reconstruction are handled consistently and are not extra
scored targets.

Previous-band feedback always comes from the model's own predictions: **no
teacher forcing in the primary experiment**. Backpropagate through the entire
training rollout without detaching state or predicted feedback. Supervise the
assembled Cartesian map, so errors are weighted by actual outdoor area rather
than giving equal weight to small inner rings and large outer rings.

An optional conditioned variant receives only an explicitly masked observed
inner region in the unchanged target encoding. It must process the inner terrain
to initialize state, then use its own outputs outside the known boundary. Observations must be masked
before interpolation, and copied exactly when reconstructing the known center.
Report oracle observations and leakage-safe predictor observations separately.

### 6.2 Initial loss

Retain the original completion experiment's loss weights for both B1 and C1,
so this run does not combine architecture and loss ablations. All components
operate on the existing normalized target scale:

```text
L = area-weighted polar smooth-L1(beta=0.02)
    + 0.50 * Cartesian MSE
    + 0.05 * radial/angular gradient-error L1
```

Gradient terms compare predicted changes with target changes; they do not force
true signal transitions to be smooth. Compute radial differences across core
boundaries, not just within bands; do not introduce a separate boundary penalty
in the first run. Angular differences include the periodic seam. Every term
uses the preserved valid-outdoor masks, excludes unavailable targets, and logs
its magnitude. Keep valid floor-saturated pixels in the primary objective.
Do not silently reweight components to make a run look better on transfer data.

### 6.3 Optimization

| Parameter | Proposed initial value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 3e-4 |
| Weight decay | 1e-4 |
| Batch size | 16 complete scene rollouts |
| Precision | CUDA FP16 AMP; geometry, reconstruction and losses in float32 |
| Gradient clipping | Global norm 1.0 |
| Warmup | 3 epochs |
| LR schedule | Reduce by 0.5 after 5 plateau epochs |
| Minimum LR | 3e-6 |
| Minimum training length | 30 epochs, not a fixed 30-epoch stop |
| Early stopping | 20 stale epochs; improvement threshold 1e-4 normalized RMSE |
| Epoch guard | 200; reaching it is not reported as convergence |
| Data workers | 4 initially |
| Seeds | Pilot 42; confirmatory repeats 123 and 2026 |
| Augmentation | Existing grouped rotations/flips; no geometric resizing |
| Checkpoint selection | Lowest in-extent validation Cartesian annulus RMSE |

The selection annulus is `32 <= r < 64`, matching the original completion
selection region, even though terrain-only supervision also covers the inner
disk. Convert normalized error to dB with `rmse_to_dB` (factor 87). Absolute
gain/path-loss offsets are not needed to compute this error, and no free-space
reconstruction identity or baseline subtraction is involved.

If a complete rollout does not fit memory, stop the pilot and propose a revised
batch/accumulation plan before the confirmatory runs. Do not silently truncate
backpropagation or reduce rollout length. Save optimizer, scaler, scheduler,
stopping state, RNG, configuration, source hashes and split metadata for resume.

## 7. Comparison plan

| Arm | Purpose | Signal conditioning |
|---|---|---|
| Reference R0 | Existing direct-prediction checkpoint | Oracle center |
| Reference R1 | Existing residual + channel normalization | Oracle center |
| Baseline B1 | One-shot polar prediction of the unchanged target | None |
| Candidate C1 | Shared polar-band prediction of the unchanged target | None |
| Optional B2 | Matched one-shot model with observed inner map | Oracle, then predictor |
| Optional C2 | Same band model with observed inner map | Oracle, then predictor |

B1 uses the existing polar encoder-decoder/recurrent family with channel-only
normalization, but predicts the existing target without an analytical inner-gain
anchor or signal input. Match its training extent, labels, loss and optimizer to C1;
keep parameter budgets within approximately 10% where feasible and report any
unavoidable difference. R0/R1 retain their original masks and are reported as
historical references, not a controlled comparison with the terrain-only arms.
The paired B1/C1 experiment isolates full-map versus band-by-band decoding;
both may use internal radial recurrence, so it is not a recurrence-versus-no-
recurrence test. Record any remaining capacity or feature differences explicitly.

Pilot B1 and C1 at seed 42. Freeze the protocol before repeating both at seeds
123 and 2026. B2/C2 are a separate matched bridge experiment, not a source of
hidden oracle information for C1. Use B2 versus C2, not R1 versus C1, to assess
the architecture under identical known-center conditioning. Further target,
loss and coordinate ablations are outside this first suite.

## 8. Evaluation

### 8.1 Extents and scored regions

| Evaluation | Scored annulus in canonical pixels | Purpose |
|---|---|---|
| In-extent | `32 <= r < 64` | Match original 64-to-128 scoring |
| Beyond training extent | `64 <= r < 128` | Match original 128-to-256 scoring |
| Fourfold center-to-extent | `32 <= r < 128` | Match original 64-to-256 completion region |
| Full predicted disk | All valid `0 < r < R` | End-to-end terrain-only map quality |

For C1, these are **scoring regions**, not supplied signal crops: it receives no
known center. B2/C2/R1 use the corresponding known center where applicable.
Report the farthest annulus separately so good predictions inside the training
range cannot hide failures beyond it.

Training labels stop at radius 64; the 256-side evaluation reaches radius 128.
The fourfold center-to-extent label does not mean that all scored radii are four
times farther than any training label. It is the deployment-style crop ratio.

### 8.2 Direct versus multiple calls

Run the band model to radius 128 in a single uninterrupted rollout, then compare
with an interrupted rollout to 64 followed by continuation to 128. Preserve the
hidden state and previous predicted bands; never inject truth at the restart.
With identical terrain availability and deterministic evaluation, both paths
should agree within numerical tolerance. This is a correctness test, not two
independent architectures.

Also test state reset/replay from previous predictions, and the existing R1
model's `64 -> 128 -> 256` chain, as separately labeled error-accumulation probes.
The second call must not treat first-stage predictions as ground truth.
Match terrain lookahead availability when comparing interrupted and direct runs.

### 8.3 Metrics and reporting

- Primary: pooled, pixel-weighted Cartesian RMSE in dB on valid outdoor pixels.
- Also report MAE, signed gain/loss bias with explicit sign, and p90/p95 error.
- Four radial bands, weak-gain buckets, and first four pixels beyond each
  conditioning boundary; measure core-seam errors separately.
- Score the unchanged encoded targets on identical primary masks; report
  endpoint-saturated and unsaturated subsets without changing the primary score.
- Check the normalized-to-dB conversion against `src\python\metrics.py`.
- Report near-origin handling, invalid coverage, building masks and clipping counts.
- Record peak GPU memory, latency per band and per image, parameter count, and
  compute/accuracy changes when angular resolution increases.
- Aggregate uncertainty over independent terrain groups, not augmented images:
  use paired terrain-group bootstrap intervals and report variation over seeds.
- Show at least five distinct terrains chosen by predeclared per-image error
  quantiles, plus radial profiles, terrain, true/predicted signal, core-boundary
  markers, and annulus-only error with fixed dB color scales.

No analytical free-space baseline is required for these comparisons. It can be
added in a later, separately calibrated target-representation experiment.

Checkpoints are selected using in-extent validation only. Freeze weights and the
evaluation protocol before inspecting longer-range scores. If longer-range
validation is subsequently used for architecture selection, disclose that use;
it is not evidence of entirely unseen-range design selection. Do not tune on test.

The existing test split has already been inspected in earlier experiments.
Use it for continuity, not as a new untouched confirmation. A final deployment
claim requires independent terrain groups or newly generated held-out scenes.

## 9. Success criteria and decisions

1. **Correctness gate:** unchanged normalized targets and valid-outdoor masks;
   no label leakage; exact split reuse; finite forward/backward passes; correct
   angular seam; chunked/continuous agreement; correct factor-87 dB conversion.
2. **Rollout value:** aim for at least 10% lower beyond-extent RMSE for C1 than
   matched terrain-only B1, with a paired terrain-group interval favoring C1 and
   consistent direction across the three seeds. Report any in-extent regression.
3. **Practical target, not a promise:** terrain-only beyond-extent error within
   10% of historical oracle-conditioned R1 (approximately 6.30 dB on the legacy
   test scoring mask) would be useful despite requiring less signal information.
   This is not a replacement for matched comparisons or compatible mask checks.
4. **No automatic 1024 claim:** successful 256 evaluation permits a larger-map
   inference demonstration, not an accuracy claim. Validate longer ranges with
   independent simulator/reference data before claiming reliable 256-to-1024
   geographic extension.

If C1 cannot beat B1, retain the simpler one-shot model and do not claim a
multi-shot improvement. If both fail at long range, inspect error growth, state
capacity, feedback stability, angular sampling and physical-scale mismatch before
expanding the search. Keeping the original target does not remove any of these
risks, and a negative result does not rule out a later excess-loss target.

### 9.1 Gate before deployment on 1024 images

Determine whether 1024 means larger geographic extent, finer resolution, or both.
Compare transmitter placement, physical pixel spacing, frequency, antenna
conventions, terrain-height encoding and intended output encoding with training.
Keeping the same target avoids an explicit wrong free-space formula, but a
network trained under one spreading regime can still learn the wrong regime
implicitly. Match the physical scale or train with verified variation/metadata
when those conditions differ. Repeated inference alone does not solve domain
shift. Do not silently clamp new physical losses into the old encoded range and
present the resulting saturated map as validated coverage.

## 10. Deliverables and execution order

1. Existing-target/geometry/mask checks and a metadata-compatibility inventory.
2. Exact target-loading parity checks; an optional unchanged float32 cache.
3. Isolated B1/C1 implementations, tests and a two-size GPU preflight.
4. Seed-42 pilots, followed by fixed-protocol seed-123/2026 repeats.
5. Frozen evaluation, machine-readable comparison, and a visual results deck.
6. A documented decision on terrain-only rollout, optional matched B2/C2
   conditioning, and whether independent larger-range simulation is justified.

New code/configuration stays under the proposed pathloss-rollout workstream;
artifacts use separate `pathloss-rollout-v1-*` run names. Preserve existing models,
datasets and reports. No data regeneration, source-model retraining, or large-map
training is authorized or performed by this document alone. Free-space
subtraction, shadow targets, changes to label scaling, new clipping masks,
MSE-primary loss and analytical output correction are explicitly deferred.

### Seed-42 implementation and launch notes

The authorized implementation is in `pathloss_rollout`. The pilot uses widths
64/128 and a 128-channel angular state, rather than the draft's 32/64 widths
and 64-channel state: this brings both exactly parameter-matched models to
466,448 parameters, within the proposed 0.3-0.6 million range. Both use the same
layers and channel-only normalization; the control has no predicted-output
feedback, while the candidate carries it across local band calls. Both use
angular recurrent state. Circular interpolation is used when upsampling angles.

The launch gate requires all correctness tests, batch-16 CUDA forward/backward
at both sizes, and 200 optimizer steps on eight training-only terrain groups.
Each model must reduce loss by at least 25% and RMSE by at least 20%, with final
subset RMSE below 10 dB. This is a learnability check, not a transfer result.
Full training restarts from seed 42, without reusing preflight weights. Both
models train to convergence before any longer-range test score is revealed.
No additional seeds or optional signal-conditioned arms are launched in this pilot.

Suite status, runtime, preflight and comparison reports are written under
`artifacts\pathloss-rollout-v1-suite`. Each model has its own resumable run
directory; snapshots and epoch checkpoints are hash-verified when mirrored
back from WSL. The runner is
`python -m experiments.polar_completion.pathloss_rollout.runner`.

### Seed-42 outcome and failure analysis (2026-12-08)

Both terrain-only models selected epoch 10 and stopped after 30 epochs under the
minimum-length/validation-plateau rules. On the 7,568 historical test images:

| Model | In-extent RMSE | Beyond-extent RMSE | Beyond-extent mean gain error |
|---|---:|---:|---:|
| One-shot control | 4.340 dB | 7.050 dB | +4.265 dB |
| Multi-shot candidate | 4.336 dB | 8.047 dB | +5.565 dB |

Positive gain error means signal is predicted too strong. Multi-shot failed the
proposed improvement criterion. This does not establish that all multi-shot
models fail, nor that retaining the original target is impossible.

**The dominant observed failure is long-range calibration, not missing texture.**
Decomposing pooled test MSE into squared global bias plus error variance, 84.9%
of the candidate's extra MSE is accounted for by its larger squared mean bias.
Removing the measured bias mathematically leaves 5.614 versus 5.813 dB error.
That is an oracle diagnostic, not a deployable correction or a proposed
ground-truth calibration step.

The model was trained for only eight 8-row steps, with predicted-row radius
features from 0 to 63/128. Transfer uses sixteen steps and radius features up to
127/128. Weight sharing did not teach the correct attenuation law or state
behavior outside that training support. Raw targets still require learning
global distance dependence; running a fixed-size band network repeatedly does
not remove that extrapolation problem. The tests below support that explanation
but do not uniquely separate coordinate shift from longer-state distribution shift.

#### Frozen validation probes

`pathloss_rollout\diagnose_failure.py` uses 259 validation scenes from all 67
validation terrain groups, selecting up to four distinct transmitters per group
with seed 42 and preferring unaugmented files. No weights are updated; test data
is not used for these interventions. Its instrumented native rollout is checked
against the original model output. Results are saved in
`artifacts\pathloss-rollout-v1-suite\failure_diagnostics\validation_probes.json`.
These subset numbers differ from the full historical-test scores above.

| Validation-only intervention | Beyond-extent RMSE |
|---|---:|
| Native one-shot | 7.276 dB |
| Native multi-shot | 8.236 dB |
| Multi-shot with correct preceding-band feedback at every outer step (oracle) | 7.122 dB |
| Multi-shot with outer predicted feedback and its availability removed | 14.315 dB |
| Multi-shot with hidden state reset at each outer step | 21.886 dB |
| Multi-shot decoding the full terrain halo before cropping each output core | 8.118 dB |
| Multi-shot with radius feature capped at the training maximum | 8.873 dB |

The oracle feedback intervention demonstrates that imperfect preceding-band
information contributes to the candidate's excess error. It changes both the
feedback values and subsequent hidden states, so it is not an additive causal
decomposition. Removing feedback is not a valid fix: the trained model depends
on it, and missing-feedback inputs are themselves a distribution shift.

**This is not evidence of runaway numerical error amplification.** A one-time
+1 dB feedback perturbation at radius 64 changes mean output by only +0.067 dB
in the next band, declining to about -0.005 dB in the last band. The RMS change
declines from 0.156 to 0.026 dB. The -1 dB probe behaves similarly. Correcting
structured feedback at every step helps, but a small isolated offset is damped.
The native hidden-state RMS changes gradually from 0.535 at row 56 to 0.594 at
row 120; no NaNs or gross numerical state explosion were observed. This does
not prove that hidden-state representations generalize correctly.

**There is a secondary core-boundary design weakness.** The current candidate
crops encoded halo features before running the decoder's radial convolutions.
Those convolutions therefore replicate each core's endpoints rather than seeing
neighboring-band decoder context. On the validation subset, beyond-extent radial
gradient-error RMSE is 2.332 dB across core seams versus 1.428 dB within cores;
the control scores 1.515 versus 1.449 dB. Decoding the halo and cropping afterward
helps only 0.118 dB without retraining, so seams are real but not the main cause.
That intervention is an inference probe, not a validated revised architecture.

**The comparison is parameter-matched, not information-flow-identical.** Both
models have angular recurrence, but the control decodes the full radial feature
map and has no prediction-feedback input. The candidate uses local windows,
compresses previous terrain into recurrent state, and feeds predictions back.
Thus the experiment changes decoder context and feedback together; its result
cannot isolate an intrinsic penalty for making multiple function calls.

Neither terrain nor state is simply ignored: zeroing terrain heights increases
multi-shot subset error to 20.940 dB, and resetting state is even worse. Capping
radius also hurts, so removing global distance information is not supported as
a remedy. Angular arc spacing doubles at transfer and remains another unisolated
distribution shift shared by both models.

Longer training is not the first remedy. Between epochs 10 and 30, candidate
training loss falls from 0.02252 to 0.01622 while in-extent validation worsens
from 4.333 to 4.485 dB. The learning preflight established basic optimization,
not long-range generalization; its passing result did not predict transfer gain.

The next controlled architecture experiment, if authorized, should retain the
target and compare local band models with **state only versus state plus
prediction feedback**, with decoder halos preserved in both. That separates
context from feedback rather than introducing another cumulative bundle.
Improving physical-range calibration remains a separate requirement; removing
feedback alone does not teach unseen distance attenuation. A learned smooth
distance component could later be tested internally without changing targets or
imposing a free-space formula, but is not established by this analysis.
No additional training was launched for the failure investigation.

### Authorized v2 protocol: corrected context, longer rollouts, realistic centers

Implementation is isolated in `pathloss_rollout_v2`; all v1 weights and results
remain frozen. Targets remain PNG/255: no FSPL subtraction, output correction,
new clipping, rescaling of nested crops, or change to outdoor/floor masks.

1. **Strict controlled pair.** Train width-64 local models with recurrent state
   only versus state plus four preceding predicted rows. Both retain identical
   modules and parameter counts, eight-row cores, channel-only normalization,
   and a separate 12-row terrain halo, preserved through the decoder. The direct
   convolutional receptive radius is nine rows; a larger-halo equivalence test
   checks sufficiency. Train radius 64 only; checkpoint-select on validation
   radius 32..64. After both converge, select the architecture by radius 64..128
   **validation** RMSE, never test RMSE. This explicitly uses beyond-training-
   extent validation for architecture selection, not checkpoint selection.
2. **Full-extent follow-up.** Fresh initialization of the selected design;
   training labels come exclusively from the same 317 training terrain groups.
   Alternate actual stopping radii 80, 96, 112 and 128 between shuffled batches,
   rotated each epoch. Crop model inputs at the selected radius and stop the
   recurrence there; pad predictions only for the existing fixed-grid loss.
   Score and checkpoint-select on the complete validation annulus 64..128.
   This is same-extent generalization across terrains, **not** strict distance
   extrapolation. Retain the frozen v1 one-shot result as a reference.
3. **Known-center follow-ups.** Train two fresh copies of the chosen design at
   full extent: one sees the oracle radius-64 center, the other sees cached
   predictions from the frozen v1 terrain-only 128-side one-shot predictor.
   That upstream model uses the same training groups, so validation/test
   centers are held out by terrain. Training centers are **in-sample, not OOF**;
   this remaining distribution difference must be reported. Add observed-value
   and known-mask channels, mask before polar interpolation, exclude the known
   disk from loss, and copy known Cartesian pixels exactly. Source padding is
   never marked known. Missing, malformed or hash-mismatched predictions fail
   explicitly; there is no oracle fallback. Record upstream checkpoint, exact
   split, native context and every cached file hash. Evaluate both conditioned
   models with both oracle and predicted centers. Select the practical pipeline
   among full-extent raw, oracle-trained and prediction-trained models using
   **predicted-center validation**, before revealing the v2 test results.

Keep the approved optimizer/loss/convergence settings: AdamW LR 3e-4, weight decay
1e-4, three warmup epochs, plateau factor 0.5/patience 5/minimum LR 3e-6,
minimum 30 epochs and 20 stale epochs with 1e-4 normalized-RMSE minimum delta;
200 epochs is a failure guard, not convergence. Loss is area-weighted polar
smooth L1 (beta .02) + .5 Cartesian MSE + .05 gradient L1. Seed 42, clip norm 1,
BF16 AMP. The CUDA smoke test found that FP16 overflows even at loss scale 1
for width 64; FP32 and BF16 backwards are finite. Both v2 arms use BF16, while
the frozen v1 reference used FP16, another reason not to interpret v2-versus-v1
differences as a single-factor architecture ablation. Use physical batches of
eight with two-step gradient accumulation
for effective batch 16 and memory headroom for the larger decoder halos.
Checkpoint model, optimizer, scaler, scheduler, convergence, RNG, history,
configuration, split and source; hash-verify Windows artifact mirrors each epoch.

Before training, run CPU contract tests, CUDA full physical-batch backwards at
both sizes (including conditioned full extent), and the unchanged 200-update
eight-training-terrain learnability gate for both strict arms: loss down at
least 25%, RMSE down at least 20%, final subset RMSE below 10 dB. Restart fresh
after the gate. This is an optimization gate, not evidence of transfer accuracy.

Report pixel-pooled Cartesian RMSE, signed gain bias, MAE, radial/gain bands and
0.05-dB histogram percentiles. Use 2,000 terrain-group bootstrap resamples for
paired beyond-extent comparisons, explicitly within a single training seed.
The historical test terrains were inspected in prior studies; they are not a
new untouched holdout. Full-extent improvements cannot establish 1024 accuracy:
larger reference labels and physical-spacing compatibility remain necessary.

Run the resumable CUDA suite from the repository root with
`python -m experiments.polar_completion.pathloss_rollout_v2.runner`.
`--preflight-only` stops after the gate; `--mirror-root` takes the existing
Windows `experiments\polar_completion` directory. Artifacts are isolated under
`artifacts\pathloss-rollout-v2-*`.

### Causal radial Mamba versus attention (2026-12-09)

The requested causal-mixer study is complete. Its implementation and runner are
isolated under `causal_mixer`; the earlier v2 rollout remains paused at its
mirrored epoch-22 feedback checkpoint. Both new pilots use the same local polar
CNN, 8-row output cores, 12-row decoder-safe halo, circular angular convolution,
unchanged terrain-only targets and **no predicted-gain feedback**. Their only
intentional architecture difference is a causal radial Mamba versus causal
radial attention with a fixed-distance relative bias. Mamba has 441,872
parameters; attention has 449,684 (1.8% more). Both use BF16, effective batch
16, AdamW and seed 42. The Mamba implementation evaluates the full causal
sequence and has not been benchmarked as an incremental cached-state service.

All 56 completion/causality tests passed; both implementations passed actual
CUDA causal-prefix/finite-gradient checks, full-size memory checks and an
independent 200-update eight-training-terrain learnability gate. Both CUDA
pilot-to-continuation checkpoint/resume smoke tests passed. Full runs started
from fresh initialization. The pilot budget was 1,000 successful optimizer
updates per arm. Full radius-64..128 validation (9,416 images in 67 terrain
groups) selected the architecture **before test evaluation**:

| Pilot | Beyond-training-extent validation RMSE |
|---|---:|
| Causal Mamba | 6.9725 dB |
| Causal attention | 9.1750 dB |

For attention minus Mamba, the paired 2,000-replicate terrain-group bootstrap
95% interval was +2.0349 to +2.3809 dB. It quantifies terrain variation for
this one seed, not training-seed uncertainty. Beyond-extent validation was
used for architecture and checkpoint selection, so this is not an unbiased
estimate of final transfer performance.

Mamba continued from its pilot checkpoint. The declared stopping rule required
at least 20,000 successful updates and 10 validation checks without a meaningful
improvement of 0.0001 normalized RMSE; it stopped at 20,000 updates. **This is
a patience stop, not evidence that extrapolation accuracy converged:** the best
beyond-extent checkpoint was the original 1,000-update pilot. The progression
demonstrates a pronounced mismatch between in-extent fitting and extrapolation:

| Updates | Beyond-extent validation RMSE | Beyond-extent gain bias | In-extent validation RMSE |
|---:|---:|---:|---:|
| 1,000 | 6.972 dB | +1.91 dB | 5.22 dB |
| 2,000 | 8.54 dB | +5.39 dB | 4.88 dB |
| 10,000 | 14.01 dB | +12.48 dB | 4.80 dB |
| 20,000 | 13.91 dB | +12.11 dB | 4.42 dB |

The frozen best Mamba checkpoint (1,000 updates) scored **7.0797 dB** RMSE,
**5.4969 dB** MAE and **+1.4143 dB** mean gain bias on the 7,568 historical
test images in the beyond-extent annulus. The earlier v1 terrain-only one-shot
reference scored 7.0503 dB on the same region, but used a different architecture,
precision and checkpoint-selection protocol; this is descriptive, not a
controlled head-to-head result. Historical test groups were inspected before
this study. There are no 1024 reference labels or verified physical spacing.

Results, validation histories, full resumable optimizer states, split and source
snapshots, and SHA-256-verified mirrored checkpoints are under
`artifacts\causal-mixer-v2-suite-seed42` and
`artifacts\causal-mixer-v2-{mamba,attention}-seed42`. The exact frozen winner
checkpoint SHA-256 is
`45857417a06587fbf769d208760d912daac95079ddb3ee10d6c57e643f729b21`.
The attention pilot was not continued after selection. The result supports
Mamba as the better **pilot** here, but does not support a claim that longer
training or Mamba alone solves unseen-range calibration.

### Repository evidence

- `experiments\polar_completion\README.md`: completed protocols and results.
- `experiments\polar_completion\model.py`: current anchors, normalization and recurrence.
- `experiments\polar_completion\geometry.py`: fixed-spacing polar/crop conventions.
- `src\matlab\difraction_and_path_loss.m`: spreading/diffraction decomposition.
- `src\python\data\generate_pathloss_images.py`: parallel decomposition and static mode.
- `src\python\models\transunet.py`: fixed-grid positional embeddings.
- `src\python\metrics.py`: normalized-error to dB scale.
