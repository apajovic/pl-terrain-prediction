# Axial-attention polar bottleneck: staged fine-tuning campaign

Status: **IN PROGRESS** (this draft is updated at the end of the campaign).

This campaign continues the axial-attention variant from the completed
10,000-update frozen-backbone bottleneck comparison
(`docs/polar-bottleneck-ablation.md`). It uses staged unfreezing to get the
best tuning-subset RMSE possible within the fixed data, objective and
architecture.

## Starting point and reference

| Model | Tuning RMSE (dB) | Comparison RMSE (dB) |
|---|---:|---:|
| Original reference (`polar-cartesian-continuation-20261104/cartesian_only/best.pth`) | 1.487 | 1.460 |
| Axial attention at 10,000 updates (start of this campaign) | 3.555322 | 3.501018 |

Protected inputs. Each stage verifies these hashes at start and end, and none of the files were modified:

* Reference `best.pth`: `db57c8a78027237c473289097df4c747da67cfbb8b8efd0299f5ff6d0cb3e884`
* Axial `last.pt` (update 10,000): `00b92bd4ee125c071287d63bdd9054e92c384373529635c13a27ad9d269d2017`
* Axial `best.pth`: `10ec623c3f93efe5cab516583576efce7febba251544dc74c03fc11a2a338a95`
* Split filename hashes (prefixes): tuning `fe7873fe33e5…`, comparison `c39826171256…`, training `4c39d8c0417b…`

## Implementation

* Runner: `src/python/run_polar_axial_finetune.py`.
  * New file. It imports helpers from `run_polar_aspp_ablation.py` and `run_polar_bottleneck_ablation.py` without modifying them.
* Config: `configs/polar-axial-finetune.json`.
* Tests: `tests/test_polar_axial_finetune.py`. These cover:
  * parameter-group freezing per scope
  * per-group LRs and warm-up
  * phase-transition loading
  * AdamW-state carry-over for the context group, with fresh state for newly trainable groups
  * exact CPU resume equivalence
  * refusal on identity mismatch

  They were run together with the existing bottleneck/ASPP tests in the WSL runtime venv (`python -m unittest`), and all pass.
* Output: `/home/apajovic/pl-terrain-prediction/output/polar-axial-finetune-20261130/<stage>/`.
  * Each stage directory holds:
    * `stage.json`: identity, lineage and parameter counts
    * `curves.json`
    * `last.pt`: full resumable state, written every 250 updates
    * `best.pth`: weights
    * `best_full.pt`: full state at the best step
    * `result.json`: sealed when the stage completes
    * `comparison.json`: written once, for phase-final stages only
  * Logs are `<stage>.log` and `<stage>.comparison.log`.
* Smoke runs live in `output/polar-axial-finetune-smoke-20261130` and include a CUDA resume smoke.

### Fixed protocol (unchanged from the ablation)

* Same training membership and the same 2,024 tuning / 6,413 comparison split of the historical 8,437-image validation set.
* Effective batch 32 (microbatch 2 × accumulation 16).
* AdamW with weight decay 5e-5; gradient clipping at 1.0.
* FP16 AMP for the model; FP32 polar→Cartesian reconstruction and loss.
* Objective: outdoor-circle Cartesian MSE.
* Only successful optimizer updates are counted, and nonfinite values fail the run.
* Metrics:
  * dB = normalized error × 87.
  * Squared errors are pooled over valid outdoor-circle pixels before the square root.
  * Predictions are unclipped.
* Validation on the tuning subset every 250 updates.
* All checkpoint selection and hyperparameter decisions use the **tuning subset only**. The comparison subset is evaluated once per phase-final checkpoint and is never used for decisions.

### Stage mechanics

* A stage starts from a sealed parent (`axial10k`, `STAGE:best` or `STAGE:last`).
* Trainable scopes:
  * `context`: axial-attention bottleneck, 3,253,504 params
  * `context_decoder`: context plus decoder/head, 3,416,585 params
  * `all`: 4,090,885 params, adding the encoder/stem/downsample group of 674,300 params
* AdamW moments carry over for parameters that were already trainable in the parent. Newly trainable parameters get fresh state and, by default, a linear warm-up.
* Schedules:
  * `constant`
  * `plateau`: halve after 4 non-improving validations, minimum relative scale 1e-6/base, early stop after 8 non-improving validations
  * `cosine`
* Resume: rerun the identical stage command and it resumes from `<stage>/last.pt`. A changed identity (config, runner hash, parent, LRs, scope, schedule) is refused.

## Phase 1: LR pilot (context only)

Three constant-LR branches start from axial `last.pt` (update 10,000). They keep its AdamW moments, use identical data order and run 1,000 updates each.

| Context LR | 0 | 250 | 500 | 750 | 1000 | s/update |
|---|---:|---:|---:|---:|---:|---:|
| 1e-5 | 3.555322 | 3.543911 | 3.536072 | 3.527491 | 3.524922 | 3.59 |
| 3e-5 | 3.555322 | 3.534347 | 3.523558 | 3.497562 | 3.479182 | 3.46 |
| **1e-4** | 3.555322 | 3.536456 | 3.461755 | 3.432122 | **3.399102** | 3.47 |
| 3e-4 (optional extra pilot) | 3.555322 | 3.748482 | 3.524905 | — | — | ~3.65 |

* 1e-4 won and was still improving, so an optional 3e-4 pilot was run.
  * It spiked: tuning 3.748 at 250, with max grad norm 0.339 versus ~0.02 normally.
  * At 500 it was still worse than 1e-4 (3.525 vs 3.462).
  * I stopped it manually at about update 500 and **discarded** it. It has no sealed result.
* **Decision: context LR 1e-4.**
* Phase-1 final (`p1-lr1e-4`, best = step 1000):
  * Tuning 3.399102 dB; comparison 3.347263 dB.
  * Comparison MAE 1.996355 dB; within ±0.5 dB 0.2904.

## Phase 2: decoder + head adaptation

Both checks start from `p1-lr1e-4:best` and train context + decoder/head (the encoder stays frozen). Context runs at 1e-4 with its AdamW state kept. The decoder/head group starts with fresh state and a 150-update linear warm-up. Each check runs 500 constant-LR updates.

| Decoder/head LR | 250 | 500 | s/update |
|---|---:|---:|---:|
| 1e-5 (0.1×) | 3.363494 | 3.320718 | 3.71 |
| **3e-5 (0.3×)** | 3.370318 | **3.314469** | 3.59 |

**Decision: decoder/head LR 3e-5.** The main phase-2 run, `p2-decoder`, continues from `p2check-dec3e-5:last`. It has the same scope, so optimizer state carries over and no warm-up is needed. It uses the plateau schedule with a 5,000-update budget.

| Update (stage) | Global | Tuning RMSE (dB) |
|---:|---:|---:|
| 250 | 11750 | 3.274651 |
| 500 | 12000 | 3.243984 |
| 750 | 12250 | 3.223435 |
| 1000 | 12500 | 3.193875 |
| 1250 | 12750 | 3.169002 |
| 1500 | 13000 | 3.166654 |
| 1750 | 13250 | 3.121015 |
| 2000 | 13500 | 3.110704 |
| 2250 | 13750 | 3.071888 |
| 2500 | 14000 | 3.047270 |
| 2750 | 14250 | 3.017223 |
| 3000 | 14500 | 2.975127 |
| 3250 | 14750 | 2.948940 |
| 3500 | 15000 | 2.902826 |
| 3750 | 15250 | 2.880796 |
| 4000 | 15500 | 2.806944 |
| 4250 | 15750 | 2.704557 |
| 4500 | 16000 | 2.604715 |
| 4750 | 16250 | 2.569805 |
| 5000 | 16500 | **2.523157** |

* Every validation improved, and improvement accelerated near the end. The plateau schedule never fired.
* The budget ended while the curve was still improving, so the decision was to move to full-network refinement.
* Run stats: 3.63 s/update; wall time 5.48 h; no skipped AMP steps.
* Phase-2 final (`p2-decoder`, best = step 5000, global 16500):
  * Tuning 2.523157 dB; comparison 2.472805 dB.
  * Comparison MAE 1.490014 dB; within ±0.5 dB 0.4022.

## Phase 3: full-network refinement

Both checks start from `p2-decoder:best`. All parameters are trainable: decoder/head 3e-5, encoder/stem 2e-6 with fresh AdamW state and a 150-update warm-up. Each check runs 500 constant-LR updates at 4.31 s/update.

| Branch | Context LR | Warm-up groups | 250 | 500 |
|---|---:|---|---:|---:|
| **p3check-ctx1e-4** | 1e-4 | encoder | 2.478986 | **2.451435** |
| p3check-ctx2e-4 | 2e-4 | encoder + context | 2.542202 | 2.486670 |

**Decision: keep context at 1e-4.** The main run `p3-full` continues from `p3check-ctx1e-4:last` with the plateau schedule and a budget of up to 10,000 updates.

_(Phase-3 curve and later stages will be filled in at completion.)_

## Recovery and continuation beyond the phase budget

On 2026-12-01 the `p3-full` logging pipe broke after the update-8,500 checkpoint
was saved. Its latest tuning RMSE was **2.079813 dB**, still improving. The
checkpoint `last.pt` and `best_full.pt` both had SHA-256
`3fb16f4b23f264cfb6b3734dcebe021de7ea31ef6e40f6f36e4a8ee119085681`.
An independent copy is retained as `p3-full-recovery-8500.pt` in the output directory.

`src/python/continue_polar_axial_finetune.py` resumes the original stage with
its unchanged identity, and sends subprocess output directly to log files. When
a stage reaches its budget or early-stops above the minimum learning rate, the
controller starts another 10,000-update stage from the tuning-selected full
checkpoint, carrying its optimizer, scaler, random and data-order state. It
starts at the previous stage's final effective group learning rates. Budgets
are therefore not a campaign stop condition; plateau counters restart at stage
boundaries. Training stops only after a stage that started at the maximum-group
LR floor of 1e-6 has eight consecutive non-improving tuning validations. The
comparison subset is evaluated once for the final tuning-selected checkpoint.

In the Debian runtime directory, restart the controller with:

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv-polar-mamba-t210/bin/python \
  /mnt/c/Users/apajovic/repos/pl-terrain-prediction/src/python/continue_polar_axial_finetune.py \
  --output output/polar-axial-finetune-20261130
```

The output directory contains `continuation-status.json`, `continuation.log`,
and the per-stage logs. The controller refuses concurrent copies, checks sealed
stage results and checkpoint hashes, and retains earlier failure records.
Stopping at a tuning plateau does not guarantee that the model beats the
reference; the historical split leakage and single-seed caveats still apply.

## Checkpoint SHA-256 (`best.pth` / `last.pt`)

| Stage | best step (global) | best.pth | last.pt |
|---|---:|---|---|
| p1-lr1e-5 | 11000 | `5999671cbb44639639542cd7c126946e1b452bb85999e8476f68e7e514c3dc89` | `7f7e99e34df511e4e2cbd217de64e952b01903bd7face1a783e3da8482bf39cd` |
| p1-lr3e-5 | 11000 | `931c7982669cafd32142c00fd928d9fdb877a88d4a99b27ab14e47577f8efddc` | `8f6fdff5d624fecab9d14bd41c2eeff175dbfbde4b01fa12dacd7e4a0b20db55` |
| p1-lr1e-4 | 11000 | `b3aa9779168fa68950a02b2a39140a6ad553b9f5bd429dd1674b94268360a284` | `68fdd7aa419d4b2f5ac5a43258fc39afb07d6f819c5f4358fb029952c5009199` |
| p2check-dec1e-5 | 11500 | `3f30eab394614ed6ea78097712475d815d48b9c84583c7253213d753950f86fb` | `19edd5291b2719231518eca2af04f1fca868a42d9304d43dc7484d61dec03a46` |
| p2check-dec3e-5 | 11500 | `d9e51fc0414da61ae9229b631ca3acc51423f45381396d4a17948456c4578817` | `51fb86509711d76eed149d7ec4a3235ba9237863885f5b709046689ed2bcbd80` |
| p2-decoder | 16500 | `2233de931fc68ee3af13fcf5675f83210b9f4dca0810763caf070bcb9a5183ce` | `a9bfbda3451fd5cab1cf0e899f3dc347f5b974d240e919ff5591709e5506cc7f` |
| p3check-ctx1e-4 | 17000 | `2939805c235d0a9fd571aa5d93e0abdba259b62acf165312397ed4414cff3c25` | `e346559cb725cfae71b6e0c652f10e731cdd293b0e7566ac9dc6d3f7c913597b` |
| p3check-ctx2e-4 | 17000 | `682d5c2166c4e657471fb714eaa074043236bdf7461480c9c9219d0855cda31f` | `f61da29fa831e7f21d5ea82e8aac9d5823c02abfa0d7dada143dbb890c0134e9` |
