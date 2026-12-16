# Frozen-backbone ASPP screening

This bounded experiment compares freshly initialized contexts inside the final
polar Transformer backbone. It does not replace the historical results report.

| Mode | Context output | Final fusion |
|---|---|---|
| `parallel` | `P(concat(x, A(x), T(x)))` | Existing projection, GroupNorm, GELU |
| `sequential` | `T(A(x))` | None |
| `transformer_only` | `T(x)` | None |

Every output is `B x 240 x 32 x 96`. Decoder U-Net skips and Transformer-internal
residuals are preserved. Parallel versus sequential changes both ASPP routing
and output bypass/fusion; sequential versus Transformer-only more directly tests
ASPP before attention. Neither direct route owns unused final fusion weights.
Old configs without `context_routing` retain parallel routing and checkpoint keys.

## Paper references and what is original to this experiment

The components have concrete literature references, but **the three exact routing
variants and frozen-backbone screening protocol are our own ablations**, not
reproductions of published architectures or claims of published radio-map results.

| Experiment | Architectural references | Repository-specific choices |
|---|---|---|
| Parallel `P(concat(x, A(x), T(x)))` | Vaswani et al. (2017), Transformer; Chen et al. (2017), DeepLabv3/ASPP | Polar position features, anisotropic six-branch ASPP and parallel three-path fusion |
| Sequential `T(A(x))` | Same Transformer and ASPP component references | Exact sequential wiring without bottleneck bypass/final fusion; our ablation, not a paper-prescribed architecture |
| Transformer-only `T(x)` | Vaswani et al. (2017) | Polar positions and removal of ASPP and final fusion; our ablation |

**Primary references:**

- Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones,
  Aidan N. Gomez, Lukasz Kaiser, Illia Polosukhin.
  *Attention Is All You Need.* NeurIPS 2017, arXiv:1706.03762.
  <https://proceedings.neurips.cc/paper/7181--attention-is-all-you-need.pdf>.
- Liang-Chieh Chen, George Papandreou, Florian Schroff, Hartwig Adam.
  *Rethinking Atrous Convolution for Semantic Image Segmentation.*
  2017 preprint, arXiv:1706.05587. DeepLabv3 adds image-level context to the
  existing ASPP family; our polar ASPP is a custom adaptation.
  <https://arxiv.org/abs/1706.05587>.

The shared encoder/decoder uses U-Net-style skips, with repository-specific polar
residual/dilated blocks, not the original U-Net implementation:
Olaf Ronneberger, Philipp Fischer, Thomas Brox.
*U-Net: Convolutional Networks for Biomedical Image Segmentation.*
MICCAI 2015, arXiv:1505.04597. <https://arxiv.org/abs/1505.04597>.

References, implementation provenance, and explicit adaptation differences for
the subsequent 10,000-update axial-attention, large-kernel and Mamba contexts are
in `polar-bottleneck-ablation.md`, under "Paper provenance and adaptation status".
No runtime source/config/checkpoint was changed to add these attributions.

## Protocol

The reference is the selected update-4,750 checkpoint:

```text
/home/apajovic/pl-terrain-prediction/output/polar-cartesian-continuation-20261104/cartesian_only/best.pth
SHA-256 db57c8a78027237c473289097df4c747da67cfbb8b8efd0299f5ff6d0cb3e884
```

Only stem, encoder stages, downsamplings, decoder, and head are copied and frozen.
The complete context is initialized from scratch in **all** modes, including the
parallel control. ASPP weights match across ASPP modes and Transformer weights
match across all modes for seed 42. The untouched checkpoint is a separate
reference, not the parallel control.

The screening budget is 1,000 successful AdamW updates per mode, with tuning
validation and resumable state every 250 updates. Effective batch is 32
(microbatch 2, accumulation 16); LR is constant `1e-5`, weight decay `5e-5`,
gradient clipping 1. Model computation uses FP16 AMP; Cartesian reconstruction
and outdoor-circle MSE use FP32. Predictions are not clipped.

The historical improvement split has 2,024 tuning and 6,413 comparison images
from the 8,437-image validation membership. Filenames, their hashes, training
membership, and order must be validated and persisted. Checkpoint selection uses
tuning alone. Comparison metrics are computed only after selection.
RMSE pools squared errors over valid outdoor-circle pixels before taking the
square root; buildings and outside-circle pixels contribute to neither numerator
nor denominator. Normalized errors are multiplied by 87 to express dB. MAE and
within +/-0.5 dB use the same pixels. Inference timings synchronize CUDA and
include FP32 reconstruction, excluding warm-up and weight loading/transfer.

## Interpretation limits

The frozen encoder and decoder were trained with parallel context, potentially
favoring that representation. These runs measure context adaptation within that
backbone, not architecture optimality from scratch. The inherited fine-tuning
LR may undertrain a new context within 1,000 updates; inspect matched-update
curves before drawing conclusions.

Augmentation preceded the historical split, and backbone training/selection
overlaps these evaluation data. All summaries must describe these as descriptive
comparisons, **not untouched-test generalization**.

No additional seeds, longer budgets, or decoder/full-network unfreezing are
authorized. If curves have not stabilized, a proposed follow-up is multiple
matched seeds and a matched adaptation schedule, subject to separate approval.

## Artifacts and execution

The dedicated runner is `src/python/run_polar_aspp_ablation.py`; its three mode
configs are separate from historical configs. Each new output directory stores
protocol and initialization manifests, progress, tuning curves, selected weights,
and last resumable training state. Smoke runs must use distinct output directories
and explicitly limited evaluation; their metrics are not screening results.

Resume uses the same runner, output directory, and arguments as the initial run.
Changing architecture, source, protocol, data membership, budget, initialization,
or reference identity must be rejected rather than treated as continuation.
Do not overwrite the source snapshot, selected reference, or completed outputs.

## Validated implementation and current run

On November 6, 2026, all 12 focused routing/runner tests and 18 existing relevant
regression tests passed using the existing WSL PyTorch environment. Two-update
CUDA smoke runs completed for all modes; rerunning identical arguments restored
their completed checkpoints without adding updates. Frozen tensors remained
identical, and all modes consumed the same 64 training samples/order.

| Mode | Total parameters | Trainable context parameters |
|---|---:|---:|
| Parallel | 4,020,741 | 3,183,360 |
| Sequential | 3,847,461 | 3,010,080 |
| Transformer-only | 3,212,661 | 2,375,280 |

The parallel fusion contributes 173,280 parameters; ASPP contributes 634,800.
All modes reuse the same 837,381 frozen backbone parameters.

Smoke artifacts are in WSL:

```text
/home/apajovic/pl-terrain-prediction/output/polar-aspp-ablation-20261106-validation-v2-smoke-s2-i1-n4
```

Smoke evaluates only four images per partition. Its metrics are **not screening
results** and support no architectural ranking.

The authorized full screening completed in WSL:

```text
/home/apajovic/pl-terrain-prediction/output/polar-aspp-ablation-20261106-seed42
```

Initial launch and exact resume command (PowerShell, from any directory):

```powershell
wsl.exe -d Debian --cd /home/apajovic/pl-terrain-prediction -- env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /home/apajovic/pl-terrain-prediction/.venv-polar-mamba-t210/bin/python /mnt/c/Users/apajovic/repos/pl-terrain-prediction/src/python/run_polar_aspp_ablation.py --output output/polar-aspp-ablation-20261106-seed42
```

The exclusive output lock rejects concurrent ownership. Resume validates the unchanged source/config/runtime
identities and restores the latest saved successful-update boundary. It does not
authorize a larger budget. All three completed checkpoints remain resumable at
update 1,000; rerunning this command does not train beyond the authorized budget.

`status.json` records live progress/failure; `summary.json` is written only after
all requested training, selected-checkpoint evaluations, reference evaluation, and
final reference-hash checks succeed. Both now report completion.

State, optimizer, scaler, RNG, and training cursor restoration are tested exactly
on CPU. CUDA attention and FP32 `grid_sample` backward can be nondeterministic;
the runtime records this limitation and does not promise bitwise CUDA trajectories
after restart. Source/config files used by the active run must not be edited.

## Completed screening results

Seed 42; 1,000 successful updates per variant. Selection used the minimum tuning
pooled RMSE among updates 0/250/500/750/1,000, choosing the earliest tie. Every
variant selected update 1,000. The reference was evaluated separately without
training or context reinitialization.

| Model | Tuning RMSE dB | Tuning MAE dB | Tuning within +/-0.5 dB | Comparison RMSE dB | Comparison MAE dB | Comparison within +/-0.5 dB |
|---|---:|---:|---:|---:|---:|---:|
| Untouched reference | 1.487351 | 0.893280 | 52.1986% | 1.459962 | 0.866020 | 53.6095% |
| Scratch parallel | 4.698816 | 3.287382 | 11.8163% | 4.647874 | 3.225495 | 12.4418% |
| Scratch sequential | 4.731902 | 3.297476 | 12.0135% | 4.687063 | 3.247849 | 12.2471% |
| Scratch Transformer-only | 5.306578 | 3.786017 | 10.2018% | 5.265498 | 3.721618 | 10.7131% |

Every evaluation covers exactly 2,024 tuning images / 73,206,939 valid pixels
and 6,413 comparison images / 238,518,945 valid pixels. Metrics pool the same
unclipped, normalized outdoor-circle errors; dB scaling is 87. These are
descriptive comparisons with historical backbone training/selection overlap and
augmentation before the split, **not untouched-test generalization**.

### Matched-update curves

| Successful update | Parallel tuning RMSE dB | Sequential tuning RMSE dB | Transformer-only tuning RMSE dB |
|---|---:|---:|---:|
| 0 | 12.767340 | 13.412896 | 15.197178 |
| 250 | 5.332786 | 5.209282 | 5.866422 |
| 500 | 4.952728 | 4.943117 | 5.527376 |
| 750 | 4.789360 | 4.819348 | 5.387589 |
| 1,000 | 4.698816 | 4.731902 | 5.306578 |

| Update block | Parallel mean training MSE | Sequential mean training MSE | Transformer-only mean training MSE |
|---|---:|---:|---:|
| 1-250 | 0.005760936 | 0.004974361 | 0.006601128 |
| 251-500 | 0.003484284 | 0.003470485 | 0.004360530 |
| 501-750 | 0.003138367 | 0.003198028 | 0.003998307 |
| 751-1,000 | 0.002948725 | 0.003027800 | 0.003791219 |

Training MSE is the mean microbatch outdoor-circle objective in normalized units;
evaluation RMSE instead uses globally pooled valid pixels. Per-update losses,
gradient norms, times, and tuning metrics remain in each variant's `curves.json`.

### Runtime

Total wall time, including setup, all three runs, evaluations, and reference
evaluation: **12,142.134 seconds (3 h 22 min 22 s)**.

| Model | Training seconds | Seconds/update | Variant wall seconds | Mean inference ms/batch | Median inference ms/batch |
|---|---:|---:|---:|---:|---:|
| Untouched reference | Not trained | Not applicable | Included in total | 49.265 | 49.252 |
| Parallel | 3,369.876 | 3.370 | 4,014.022 | 49.575 | 49.558 |
| Sequential | 3,233.069 | 3.233 | 3,883.313 | 55.535 | 56.111 |
| Transformer-only | 3,357.421 | 3.357 | 3,967.932 | 47.193 | 47.123 |

Inference uses the same batch size 2, excludes 5 warm-ups, and records 20
CUDA-synchronized repetitions of FP16 model plus FP32 Cartesian reconstruction.
Data loading, host-to-device transfer, checkpoint loading, and backbone transfer
are excluded. Timings are short per-model blocks, not interleaved trials, so
latency ordering is descriptive. Runtime: RTX 3090, PyTorch 2.10.0+cu130,
CUDA 13.0, Python 3.13.5; TF32 and cuDNN benchmarking disabled.

### Integrity and identities

Post-run verification loaded every resumable checkpoint and confirmed its state
integrity digest, 1,000 updates in every AdamW parameter's step counter, finite
optimizer/model tensors, selected update, and replay-valid training cursor.
Each mode consumed 32,000 samples with identical order/permutation/cursor.
All transferred tensors in last state, embedded selected state, and `best.pth`
match the untouched reference exactly. The reference file hash and active
source/runner hashes remained unchanged.

All filenames and source/config/runtime identities are in `protocol.json`;
per-tensor scratch initialization and expected excluded reference context keys
are in each `initialization.json`. Checkpoints stay in the WSL directory above.

```text
SHA-256 identities
Reference checkpoint:
  db57c8a78027237c473289097df4c747da67cfbb8b8efd0299f5ff6d0cb3e884
Protocol file:
  71c25600928a09f4766b37a04b951a8f30fe69d9dc5125a98b955a6b65d0d25f
Protocol semantic identity used by resume:
  2fc3cc94dc3b85f4cc6daf32cc81fa2116903113285db7d19c83dc617ef2a3fd
Original validation filenames:
  c064006528b85c0962555de456d9521816a317d8d5937194485688af3e52ff67
Training filenames:
  4c39d8c0417b788d93e4a5d4f643ef0098d06e31b5624de7e6d558327c5cdc4c
Tuning filenames:
  fe7873fe33e5f56777aab5c8c8c1fc66523c5ec5aa88b6eab1b93790560be0b9
Comparison filenames:
  c39826171256ddfd2543b1e38865aa95840f60ed20bbaefb76daa1a8203f781c
Consumed training order:
  d45e3ed957a76ea8293d7449bb227901e44877894932f3fa08f506d734efc6f1
Frozen backbone tensor-state hash:
  01a10233ba2271c1675dafcac8805cb44d35505fb6e45807dc6942346fe11bb0
Matched scratch Transformer tensor-state hash:
  bbd48ab91931a0beeeb9cb4cc2687cddc3a9894dce9ec0b7e0ec2444c54ca52c
Matched scratch ASPP tensor-state hash:
  6d2b7664c3d6bb0550cbe33db219cfa265a34cac3071f438dc54c17f5786001c

Parallel best.pth:
  a3b3db806444ed981816bae2118f2f67f135030b57d635b07122653e3c7f2168
Parallel last.pt:
  78d0f9a30fb7bc01069d7f542915836f8dcabca5a3ac8fd43436d267dbb23e9d
Sequential best.pth:
  489f80cdb5c8487d5c9c52a2657bc438545fd6c37cb092c1d0ade520ec3efd39
Sequential last.pt:
  f4a262ab8274d280f0c89d23a715e5f4aa012aadd27b5907d0aefa8c59d26bb8
Transformer-only best.pth:
  6c4d16a51c1d6a56fa8ac7107242e664b6191b0a864adbb2ec363ab8fa55a99c
Transformer-only last.pt:
  3b84d08cb73e42b4360f935aed899c9b4064f8d000fb40d03e701db6b6add719
```

Module initialization seeds are 1,043 (Transformer), 1,044 (ASPP), and 1,045
(parallel fusion), derived deliberately from run seed 42. These scratch weights
are distinct from reused context weights; only the frozen backbone is transferred.

### Interpretation and proposed follow-up

Parallel and sequential differ by only 0.039190 dB comparison RMSE in this
single-seed screening, and their tuning curves cross. Sequential improves on
Transformer-only by 0.578435 dB comparison RMSE under the frozen-backbone protocol.
These are observed differences, not statistically confirmed architectural
superiority. Parallel versus sequential also removes fusion/bypasses, so it
cannot isolate ASPP routing.

All three curves still improve at update 1,000, and all scratch contexts remain
far behind the reused reference. This is consistent with insufficient adaptation
at the inherited `1e-5` LR and/or frozen-backbone representation constraints; this
screening cannot distinguish those explanations. The parallel-trained frozen
encoder/decoder may favor parallel representations. Historical overlap and
augmentation-before-split also preclude untouched-test claims.

A proposed, **not launched**, confirmation is a tuning-only matched adaptation
schedule (including a scratch-context LR assessment), followed by multiple matched
seeds and a common, separately approved budget. Decoder/full-network unfreezing
would be a separate experiment. No additional seed or update was run.
