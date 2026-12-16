# ASPP bottleneck ablation handoff

## Objective and exact architecture definitions

Implement and run a bounded experiment measuring the effect of ASPP placement
and removal in the final polar Transformer. Reuse the final checkpoint's
encoder and decoder, but train newly initialized bottlenecks.

Let `x` be the encoder output, `A` the polar ASPP, `T` the four-layer
Transformer, and `P` the existing projection plus GroupNorm/GELU.

1. **Current parallel:** `P(concat(x, A(x), T(x)))`.
2. **Sequential, explicitly requested:** **`T(A(x))` only**. Remove every
   bottleneck bypass and the final concatenation/fusion projection. Do not
   implement residual ASPP enrichment or retain an `x`/`A(x)` output bypass.
3. **No ASPP, Transformer only:** **`T(x)` only**, with no bottleneck bypass
   or final concatenation/fusion projection.

Preserve the encoder-to-decoder U-Net skip connections in every variant.
"Remove all bypasses" refers to bottleneck paths, not decoder skips.
Preserve residual connections internal to the existing Transformer layers.
All three context outputs must have shape `B x 240 x 32 x 96`.

Parallel versus sequential changes both routing and final fusion/bypasses.
It is not an isolated ASPP-routing comparison. Sequential versus Transformer
only more directly tests ASPP before attention. Report these distinctions,
parameter differences, and the frozen-backbone limitations explicitly.

## Starting checkpoint and runtime

Repository: `C:\Users\apajovic\repos\pl-terrain-prediction`.
CUDA runtime is registered WSL distro **Debian**, with repository
`/home/apajovic/pl-terrain-prediction` and Python:

```text
/home/apajovic/pl-terrain-prediction/.venv-polar-mamba-t210/bin/python
```

Final selected raw model checkpoint:

```text
/home/apajovic/pl-terrain-prediction/output/polar-cartesian-continuation-20261104/cartesian_only/best.pth
SHA-256: db57c8a78027237c473289097df4c747da67cfbb8b8efd0299f5ff6d0cb3e884
```

The selected checkpoint is fine-tuning update 4,750, not the update-5,000
last checkpoint. Never overwrite it or the completed continuation outputs.
Verify its hash before and after the experiment.

The architecture used to train it has an immutable source snapshot:

```text
/home/apajovic/pl-terrain-prediction/output/polar-medium-transformer-continuation/source
```

Do not edit that snapshot. Inspect it and ensure the new experiment uses the
matching architecture plus the explicitly implemented routing change.
Avoid accidentally importing the snapshot's unchanged `HybridContext` instead
of the new routing implementation; verify the active module path.

One CUDA-visible RTX 3090, 24 GB. Do not assume a second GPU is available.
Native Windows Python for documentation/tests:
`C:\Users\apajovic\AppData\Local\Programs\Python\Python312\python.exe`.
Use existing dependencies; do not install unless a required command fails
because a dependency is missing.

## Existing implementation and prior art

- `src\python\models\polar_hybrid.py`: `PolarASPP`,
  `PolarTransformerMixer`, `HybridContext`, and the enclosing encoder/decoder.
  Current `HybridContext.forward` independently calls ASPP and Transformer
  on `x`, concatenates with `x`, then projects.
- `src\python\run_polar_improvement.py`: Cartesian-only objective, FP32 loss,
  continuation, reproducible splits, checkpoint selection, and resume logic.
  Reuse its mechanisms where practical rather than building a second trainer.
- `src\python\train.py`: accumulation, AMP/scaler, clipping, and optimizer
  update accounting. Loss dispatch expects the appropriate loss subclass;
  examine the improvement runner's Float32Loss integration.
- `output\report-original-10percent-20261105\polar_transformer-config.json`:
  architecture reference only. Its training LR/loss/output paths are not the
  final fine-tuning protocol and must not be blindly reused.
- `tests\test_polar_improvement.py`: existing runner tests.
- `docs\polar-experiment-results.md`: historical protocols and limitations.

Final model settings: polar input 256 x 768, widths 40/80/160/240, depths
1/1/2/2, encoder dilations 1/1/2/4, ASPP rate 4, Transformer 4 layers,
4 heads, FFN ratio 3, dropout 0.05, independent layer initialization.
ASPP has pointwise, local, radial, angular, mixed, and pooled branches.

## Required implementation

1. Add explicit context routing modes with current parallel behavior as the
   default. Keep old configs/checkpoints compatible. Sequential and
   Transformer-only must not instantiate unused final fusion weights.
   Reject invalid combinations rather than silently falling back.
2. Add a dedicated ablation runner and three configs, with unique experiment
   output paths. Do not modify the current report or replace existing results.
3. Transfer only the stem, encoder stages, downsamplings, decoder, and head
   from the verified checkpoint. Reinitialize the complete context for every
   variant, including the parallel control.
4. Assert that all transferred keys and tensor shapes match exactly. Log
   explicitly expected excluded context keys; do not hide load errors behind
   unrestricted `strict=False`. Verify copied tensors against the checkpoint.
5. Freeze transferred parameters. Keep gradients flowing through the frozen
   decoder to the context; do not wrap the decoder in `no_grad()` or detach
   the context output. Frozen encoder computation can avoid autograd.
6. Use identical Transformer initialization across the three variants for
   each seed, and identical ASPP initialization for the two ASPP variants.
   Seed modules deliberately; different construction order must not change
   supposedly matched initialization. Save an initialization manifest/hash.
7. Create fresh AdamW/scaler state for each new run. Implement exact,
   validated resume from its own checkpoints, including model, optimizer,
   scaler, scheduler if used, step, selection history, RNG, and data order.
   Refuse resume across architecture/protocol/checkpoint identities.
8. Track successful optimizer updates, not just microbatches. Fail explicitly
   on nonfinite outputs/losses or invalid masks. Do not count skipped AMP
   optimizer steps as completed training updates.

## Initial bounded screening run

Implement and execute one matched seed (42), **1,000 successful optimizer
updates per variant**, with validation every 250 updates. This is the initial
screening experiment, not authorization for unlimited continuation.

- Same training filename membership, batches, order, and validation identities
  for all variants. Recover and validate the earlier improvement runner's
  split manifests/protocol rather than using the presentation split as tuning.
- Reuse its 2,024-image tuning subset and 6,413-image comparison subset from
  the original 8,437-image polar validation membership where reproducible.
  Select checkpoints using tuning only; evaluate the comparison subset after
  selection. Record filename hashes and the final selection rule.
- Effective batch 32: microbatch 2, accumulation 16.
- AdamW LR 1e-5, weight decay 5e-5; gradient clipping 1.
- FP16 AMP model computation; FP32 polar-to-Cartesian reconstruction and loss.
- Final objective: outdoor-circle Cartesian MSE only.
- Use a constant LR for this matched-budget screening. Do not silently apply
  variant-specific early stopping or unequal budgets.
- Save resumable state every 250 updates and at completion; best weights and
  last resumable state are distinct artifacts.
- Evaluate the untouched final checkpoint as a separate reference, not as
  the trained parallel ablation control.

The LR inherited from final fine-tuning may be conservative for a freshly
initialized context. Inspect training curves and document this limitation.
Do not infer architectural superiority from an undertrained variant; propose
a matched follow-up if the screening has not stabilized.
Do not start additional seeds, longer runs, or decoder/full-network unfreezing
without approval. A later confirmation should use multiple seeds and matched
adaptation schedules.

## Evaluation and interpretation

Use identical reconstruction, masks, normalization, and unclipped predictions:
normalized gain error multiplied by 87 gives dB. Pool squared error over valid
outdoor-circle pixels before taking RMSE; do not average image RMSE values.
Buildings and outside-circle pixels are excluded from numerator/denominator.

Report:

- Tuning-selected and comparison-set RMSE, MAE, and within +/-0.5 dB.
- Curves at matched updates, best update, total wall time, training seconds
  per update, parameter counts, and trainable parameter counts.
- Synchronized inference timings at the same batch size with warm-up excluded,
  including FP32 reconstruction. State loading/transfer scope.
- Untouched checkpoint reference, all checkpoint hashes, seeds, and split
  manifests. Distinguish scratch context initialization from weight reuse.

The reused encoder and decoder were trained with the parallel ASPP context,
which may favor that representation. Frozen-decoder results measure adaptation
within this backbone, not architecture optimality from scratch.

Augmentation occurred before the historical split, and the reused backbone has
historical selection/training overlap. These are descriptive comparisons,
not untouched-test generalization claims. Keep that caveat in every summary.

## Validation and parallel-work boundaries

Add focused tests for exact routing (including spies proving sequential
Transformer receives ASPP output), output shapes, unchanged default behavior,
expected state-dict compatibility, matched initialization, frozen parameter
invariance, nonzero context gradients, and resume equivalence.
Run existing relevant tests and a short CUDA smoke run before the full budget.
Verify frozen weights remain identical at the end of training.

The worktree is already dirty. Preserve all unrelated edits.
The presentation is being maintained independently: do not edit
`src\python\build_results_presentation.py`, `tests\test_results_presentation.py`,
`docs\polar-transformer-results.html`, or current report metric/timing artifacts.
Prefer new configs/runner/tests plus a surgical model-routing change.
Write experiment artifacts into a new, uniquely named `output` directory.
Do not commit, push, restart MLflow, or start restart supervisors.
Inspect existing processes before using the GPU; do not stop unrelated ones.
The user previously stopped background shells; this handoff authorizes only
the bounded ablation work, not persistent services.

Finish with implementation paths, run status, measured results and limitations,
resume commands, and any proposed next experiment. If blocked, state the exact
blocker and preserve completed artifacts.
