# Polar Model Experiment Roadmap

## Objective

Select and scale a polar path-loss model that improves masked Cartesian
prediction accuracy while keeping training and inference cost practical.

The current finalists are:

1. Dilated polar encoder with axial Mamba.
2. Dilated polar encoder with Polar ASPP and a bottleneck Transformer.

The short module experiment favored axial Mamba, but the difference from the
Transformer was small and the Transformer was still improving at the end of
the eight-epoch budget. Resolution, optimization budget, and validation
aggregation must therefore be controlled before selecting either family.

## Experimental invariants

All architecture comparisons must use:

- The same deterministic dataset split and documented random seeds.
- The same effective batch size, using gradient accumulation when needed.
- The same number of optimizer updates rather than only the same epoch count.
- Step-based warm-up and cosine decay.
- Global masked Cartesian MSE as the primary selection metric.
- The same circular and building masks.
- Distillation disabled until architecture selection is complete.
- Automatic full-state checkpoint resume.
- At least 20% GPU-memory headroom.

Secondary metrics are masked Cartesian RMSE, mean and p95 per-image error, raw
polar MSE, throughput, training time, inference latency, peak memory, and model
size.

## Phase 0: experiment infrastructure

### Work

- Replace the fixed 256x256 polar transform with configurable radial height
  and angular width.
- Keep Cartesian targets and masks at their independently configurable output
  size, initially 256x256.
- Verify all polar models and geometry losses support rectangular tensors.
- Aggregate validation squared-error sums and valid-pixel counts over the
  complete dataset before calculating masked Cartesian MSE.
- Add optimizer-step-based warm-up/cosine scheduling and optional maximum
  optimizer-step budgets.
- Preserve scheduler position, optimizer step, and gradient-scaler state in
  resumable checkpoints.
- Log individual loss components.
- Record the effective batch size, optimizer updates, seed, resolution, model
  parameters, and environment in every experiment result.

### Exit criteria

- A 256x512 batch passes through both finalists and returns the same polar
  shape.
- Wrapped output remains 256x256.
- Masked validation metrics are invariant to validation batch partitioning.
- Interrupted step-budget training resumes without repeating optimizer steps.

### Results

Status: Pending.

Implementation and validation results will be recorded in
`docs/polar-experiment-results.md`.

## Phase 1: dataset-level transformation floor

### Work

Evaluate the fixed validation split from the original Cartesian gain maps.
Resize each Cartesian source to the canonical 256x256 evaluation canvas,
unwrap it directly to each candidate resolution with differentiable bilinear
sampling, wrap it with `DifferentiablePolarToCartesian`, and compare it with
the canonical Cartesian target under the same circular and building masks used
during training.

The existing `gainMap_unwrap` and `buildingMap_unwrap` datasets are stored at
256x256 despite older configuration fields containing 896 samples. They must
not be upscaled to estimate a high-resolution transform floor. Any selected
higher resolution requires regenerating both inputs and targets from the
Cartesian originals.

Candidate radial x angular resolutions:

| Radial | Angular |
|---:|---:|
| 256 | 256 |
| 256 | 512 |
| 256 | 768 |
| 256 | 896 |
| 512 | 512 |
| 512 | 896 |

Report:

- Global masked MSE and RMSE.
- Mean, median, and p95 per-image MSE.
- Valid-pixel count.
- Images per second and total wrapping time.
- Error reduction relative to 256x256.

### Exit criteria

Select the lowest-cost resolution near the transform-error knee. Prefer an
angular increase unless additional radial samples provide a clearly better
accuracy/cost tradeoff.

### Results

Status: Pending dataset-level measurement.

Existing single-image legacy measurements indicate that angular-first scaling
is promising, but they are not sufficient for model selection.

## Phase 1B: regenerate high-resolution polar datasets

The repository's complete polar input and target datasets are stored at
256x256. Before training above that resolution:

- Regenerate building-map inputs from `data/v3/buildingMap`.
- Regenerate gain-map targets from `data/v3/gainMap`.
- Preserve radial x angular dimensions without resizing them back to 256x256.
- Use deterministic filenames and atomic writes.
- Store each resolution in a distinct directory.
- Verify file counts, dimensions, and a sampled Cartesian round trip.

Generate only resolutions retained by the transform-floor decision. Do not
create every possible resolution preemptively.

### Results

Status: Complete.

Generated and verified:

- `buildingMap_unwrap_256x512` and `gainMap_unwrap_256x512`
- `buildingMap_unwrap_256x768` and `gainMap_unwrap_256x768`
- `buildingMap_unwrap_256x896` and `gainMap_unwrap_256x896`

Building maps use nearest-neighbor sampling to preserve categorical edges.
Gain maps use linear sampling because sampled reconstruction tests reduced
masked MSE by approximately 55-61% relative to nearest-neighbor targets.

## Phase 2: resolution and architecture screening

### Round 1

Evaluate both finalists at:

- 256x256
- 256x512
- 256x768
- 256x896

Use seed 42, 1,000 optimizer steps, validation every 250 steps, and an
effective batch size of 32. Adjust the micro-batch and accumulation count per
model and resolution.

### Round 2

Keep the best two resolutions per architecture and run 3,000 optimizer steps
with seeds 42, 1337, and 2026.

### Decision rule

Select configurations using the Pareto frontier of masked Cartesian MSE,
training time, and memory. Increase resolution only when it reduces model MSE
by approximately 3% or more without exceeding approximately twice the training
cost, unless it materially changes tail error.

### Results

Status: Pending Phase 0 and Phase 1.

## Phase 3: family-specific tuning

Use successive halving independently for Mamba and Transformer. Do not force
both families into the same hyperparameter grid.

### Axial Mamba search space

| Parameter | Values |
|---|---|
| Mixer blocks | 1, 2, 3 |
| State dimension | 8, 16, 32 |
| Expansion | 1, 2 |
| Local convolution width | 3, 4 |
| Angular context | 4, 8, 16 |
| Dropout | 0, 0.05, 0.1 |
| Learning rate | 2e-4, 4e-4, 8e-4 |
| Weight decay | 1e-5, 5e-5, 2e-4 |

### ASPP and Transformer search space

| Parameter | Values |
|---|---|
| Transformer layers | 2, 4, 6 |
| Attention heads | 4, 8 |
| MLP ratio | 2, 3, 4 |
| Dropout | 0, 0.05, 0.1 |
| ASPP rate | 2, 4, 6 |
| Learning rate | 2e-4, 4e-4, 8e-4 |
| Weight decay | 1e-5, 5e-5, 2e-4 |

### Budget

1. Screen 12-16 candidates per family for 1,000 optimizer steps.
2. Continue the best four per family to 3,000 optimizer steps.
3. Evaluate the best two per family over three seeds.

Do not prune from the first validation because the Transformer has previously
shown slower convergence.

### Results

Status: Pending Phase 2.

## Phase 4: parameter scaling

Scale each tuned family through comparable tiers:

| Tier | Encoder widths |
|---|---|
| Small | 32, 64, 128, 192 |
| Medium | 40, 80, 160, 240 |
| Large | 64, 128, 256, 384 |

The large tier should be compared with the approximately 6.6M-parameter
Compact Polar TransUNet. Match optimizer updates, selected resolution, loss,
effective batch, and seed budget.

### Results

Status: Pending Phase 3.

## Phase 5: multiscale high-resolution hybrid

Only after the individual modules demonstrate independent value, evaluate:

```text
polar dilated encoder
        |
higher-resolution axial Mamba
        |
additional spatial reduction
        |
Polar ASPP + bounded Transformer
        |
polar decoder with skip connections
```

For wide angular inputs, reduce angular tokens before full attention while
preserving the higher-resolution Mamba path.

### Results

Status: Pending Phase 4 evidence.

## Phase 6: full-data finalist training

Train the best Mamba and best Transformer systems on all 56,248 samples.

- Maximum 180 epochs or the equivalent documented optimizer-step budget.
- Three seeds.
- Early stopping after 15 validation checks without improvement.
- Architecture-specific micro-batches with a common effective batch.
- Distillation disabled.

Compare against the Compact Polar TransUNet, the focused TransUNet, and usable
Mamba baselines.

### Results

Status: Pending finalist selection.

## Phase 7: loss and distillation refinement

After selecting the architecture, tune only the final objective:

| Parameter | Values |
|---|---|
| Distillation weight | 0, 0.05, 0.1, 0.2 |
| Radial blend | 0.25, 0.5, 0.75 |
| Cartesian weight | 0.25, 0.5, 1.0 |
| Gradient weight | 0.02, 0.05, 0.1 |
| L1 weight | 0, 0.01, 0.02 |

Possible teachers are the existing large TransUNet, the best Transformer, or
an ensemble of the final Mamba and Transformer models.

### Results

Status: Pending architecture selection.

## Result documentation

Every phase must append to `docs/polar-experiment-results.md`:

- Date and repository revision.
- Configuration and command.
- Dataset split, resolution, and seeds.
- Resume/checkpoint behavior.
- Aggregate metrics and resource measurements.
- Failures or unavailable dependencies.
- Interpretation and the decision gate for the next phase.

Large generated CSV, JSON, checkpoints, and logs remain under `output/`; the
Markdown document records the durable summary and references those artifacts.
