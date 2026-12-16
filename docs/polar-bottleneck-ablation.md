# Frozen-backbone bottleneck comparison: 10,000 updates

## Outcome

All four seed-42 variants completed **10,000 successful optimizer updates**.
Every variant selected update 10,000 using tuning RMSE only. Axial Mamba had
the lowest comparison RMSE, narrowly ahead of axial attention. This single-seed
comparison does not establish architectural superiority.

The encoder and decoder were previously trained with parallel Transformer+ASPP.
These results measure scratch-context adaptation to that frozen representation,
not end-to-end architecture optimality. Historical backbone training/selection
overlap and augmentation before the split mean these are descriptive comparisons,
**not untouched-test generalization**.

| Model | Tuning RMSE dB | Tuning MAE dB | Tuning within +/-0.5 dB | Comparison RMSE dB | Comparison MAE dB | Comparison within +/-0.5 dB |
|---|---:|---:|---:|---:|---:|---:|
| Untouched reference | 1.487351 | 0.893280 | 52.1986% | 1.459962 | 0.866020 | 53.6095% |
| Fresh parallel control | 3.587823 | 2.207585 | 26.1098% | 3.541519 | 2.161199 | 27.2208% |
| Axial attention | 3.555322 | 2.164637 | 26.8061% | 3.501018 | 2.108340 | 27.9726% |
| Large-kernel convolution | 3.680793 | 2.310763 | 22.9724% | 3.640248 | 2.267406 | 23.7878% |
| Axial Mamba | 3.541998 | 2.160540 | 26.4073% | 3.492228 | 2.107529 | 27.4818% |

Mamba improves comparison RMSE over the fresh parallel control by 0.049291 dB;
axial attention improves it by 0.040502 dB. Mamba versus axial attention differs
by only 0.008789 dB. Axial attention instead has the highest within-0.5 dB fraction
among newly trained contexts. No uncertainty intervals or multi-seed confirmation
were collected.

## Implemented architectures

Every context preserves `B x 240 x 32 x 96`, the decoder's U-Net skips, and its
own internal residuals. The new alternatives replace the entire original context,
not just its Transformer branch; they have no external ASPP/final parallel fusion.
Their internal local mixing, residual/fusion policies, depths, and capacities
differ, so this is a comparison of specified modules, not isolated mixer types.

| Variant | Context |
|---|---|
| Parallel | Original four-layer Transformer and ASPP on independent paths; concatenate with input, then project/GroupNorm/GELU |
| Axial attention | Four blocks of local 3x3 depthwise mixing, radial then angular attention (4 heads), and pointwise MLP ratio 3 |
| Large kernel | Four blocks of 11x31 depthwise convolution and pointwise MLP ratio 3 |
| Axial Mamba | Two existing `AxialPolarMambaBlock` modules, bidirectional radial/angular scans, local branch, internal fusion/residual |

Axial attention learns angular relative bias from sine/cosine differences and
radial relative bias from signed/absolute normalized distances. Convolutions wrap
angle and replicate radial boundaries. Mamba uses the existing angular overlap
of 8, not an assertion of exact circular equivariance. Dropout is 0.05.

Implementation paths:

```text
src\python\models\polar_bottlenecks.py
src\python\run_polar_bottleneck_ablation.py
configs\polar-bottleneck-ablation.json
tests\test_polar_bottlenecks.py
```

The runner reuses unchanged training, evaluation, source verification, and exact
resume utilities from `run_polar_aspp_ablation.py`. It explicitly loads the active
new bottleneck and existing Mamba modules alongside immutable backbone dependencies.
The prior ASPP runner/model identities and completed results were preserved.

## Paper provenance and adaptation status

These are **paper-inspired custom polar contexts, not paper reproductions**.
The source papers support architectural ideas, not the accuracy measured here.
No published source is claimed for our exact frozen-backbone protocol, selected
depths/widths, initialization seeds, polar padding/biases, or training budget.
An experiment's attribution must distinguish the paper's contribution from the
implemented adaptation and identify whether author code was actually reused.

| Tested component | Primary references | What was used and what differs |
|---|---|---|
| Axial attention | [A1], [A2] | Axis-factorized attention. Our code implements radial then angular PyTorch multi-head attention, a custom sine/cosine angular bias and signed/absolute radial bias, local convolution, GroupNorm/channel MLP, and four blocks. It does not reproduce Axial-DeepLab's position-sensitive attention formulation or full architecture; no author axial-attention implementation was imported. |
| Large-kernel convolution | [C1] | Large depthwise spatial mixing is the motivating idea. Our four 11x31 anisotropic polar blocks have custom padding, GroupNorm and channel MLPs. They do not implement RepLKNet's full architecture, training recipe, or structural re-parameterization. |
| Axial Mamba | [M1]; [M2], [M3] as related vision/radio-map work | The actual reused primitive is `mamba_ssm.Mamba` from the authors' Mamba library, installed as 2.3.2.post1. Our existing `AxialPolarMambaBlock` supplies the bidirectional axis scans, angular overlap, local branch, and fusion; two blocks are stacked. This is neither VMamba SS2D nor the RadioMamba architecture. |
| Transformer+ASPP control | [B1], [B2] | Multi-head Transformer layers and the ASPP family of multiscale context modules. Our polar positions, six anisotropic ASPP branches, and input/ASPP/Transformer parallel fusion are custom, not an architecture reproduced from either paper. |
| Shared encoder/decoder | [B3] as architectural background | U-Net-style encoder/decoder skips; the actual polar residual/dilated backbone and transferred checkpoint are repository-specific, not the original U-Net. |

The earlier 1,000-update sequential/no-ASPP experiment is documented in
`polar-aspp-ablation.md`. Its exact wiring and frozen-context retraining were our
own ablations, not experiments claimed to come from a cited paper. Fourier,
wavelet, shifted-window, and strip-pooling alternatives were discussed but were
**not implemented or trained** in this comparison.

### Concrete references

- **[A1] Jonathan Ho, Nal Kalchbrenner, Dirk Weissenborn, Tim Salimans.**
  *Axial Attention in Multidimensional Transformers.* 2019 preprint,
  arXiv:1912.12180. Axis-wise attention/axial Transformers.
  Primary source: <https://arxiv.org/abs/1912.12180>.
- **[A2] Huiyu Wang, Yukun Zhu, Bradley Green, Hartwig Adam, Alan Yuille,
  Liang-Chieh Chen.** *Axial-DeepLab: Stand-Alone Axial-Attention for Panoptic
  Segmentation.* ECCV 2020, arXiv:2003.07853. Axial attention for dense prediction
  and position-sensitive attention.
  Primary source: <https://www.ecva.net/papers/eccv_2020/papers_ECCV/html/1564_ECCV_2020_paper.php>.
- **[C1] Xiaohan Ding, Xiangyu Zhang, Jungong Han, Guiguang Ding.**
  *Scaling Up Your Kernels to 31x31: Revisiting Large Kernel Design in CNNs.*
  CVPR 2022, pp. 11963-11975, arXiv:2203.06717. RepLKNet/large depthwise kernels.
  Primary source: <https://openaccess.thecvf.com/content/CVPR2022/html/Ding_Scaling_Up_Your_Kernels_to_31x31_Revisiting_Large_Kernel_Design_CVPR_2022_paper.html>.
- **[M1] Albert Gu, Tri Dao.** *Mamba: Linear-Time Sequence Modeling with
  Selective State Spaces.* COLM 2024; preprint 2023, arXiv:2312.00752.
  Primary paper: <https://arxiv.org/abs/2312.00752>.
  Author implementation actually used as a dependency:
  <https://github.com/state-spaces/mamba>.
- **[M2] Yue Liu, Yunjie Tian, Yuzhong Zhao, Hongtian Yu, Lingxi Xie,
  Yaowei Wang, Qixiang Ye, Jianbin Jiao, Yunfan Liu.**
  *VMamba: Visual State Space Model.* NeurIPS 2024, arXiv:2401.10166.
  Related vision-SSM work, not the block implemented here.
  Primary source: <https://proceedings.neurips.cc/paper_files/paper/2024/hash/baa2da9ae4bfed26520bb61d259a3653-Abstract-Conference.html>.
- **[M3] Honggang Jia, Nan Cheng, Xiucheng Wang, Conghao Zhou, Ruijin Sun,
  Xuemin Shen.** *RadioMamba: Breaking the Accuracy-Efficiency Trade-Off in Radio
  Map Construction Via a Hybrid Mamba-UNet.* IEEE Transactions on Network Science
  and Engineering, 2025, DOI:10.1109/TNSE.2025.3617102; arXiv:2508.09140.
  Related radio-map motivation, not a reproduced architecture or reused
  RadioMamba implementation.
  Paper: <https://arxiv.org/abs/2508.09140>.
  Author repository with publication metadata: <https://github.com/UNIC-Lab/RadioMamba>.
- **[B1] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones,
  Aidan N. Gomez, Lukasz Kaiser, Illia Polosukhin.** *Attention Is All You Need.*
  NeurIPS 2017, arXiv:1706.03762.
  Primary source: <https://proceedings.neurips.cc/paper/7181--attention-is-all-you-need.pdf>.
- **[B2] Liang-Chieh Chen, George Papandreou, Florian Schroff, Hartwig Adam.**
  *Rethinking Atrous Convolution for Semantic Image Segmentation.*
  2017 preprint, arXiv:1706.05587. DeepLabv3, including augmenting the existing
  ASPP design with image-level features.
  Primary source: <https://arxiv.org/abs/1706.05587>.
- **[B3] Olaf Ronneberger, Philipp Fischer, Thomas Brox.**
  *U-Net: Convolutional Networks for Biomedical Image Segmentation.*
  MICCAI 2015, arXiv:1505.04597.
  Primary source: <https://arxiv.org/abs/1505.04597>.

## Protocol and validation

Only stem, encoder stages, downsamplings, decoder, and head were copied from the
selected historical update-4,750 checkpoint and frozen. All four complete contexts
were initialized from scratch; the parallel control reused the earlier screening's
initialization, not its trained weights. Backbone transfer checks exact keys,
shapes, dtypes, and tensor equality. Decoder computation remains differentiable
so gradients reach the trainable context.

Run seed 42; replacement initialization seeds are 2,043 (axial attention), 2,044
(large kernel), and 2,045 (Mamba). Parallel module seeds are 1,043 (Transformer),
1,044 (ASPP), and 1,045 (fusion). Per-tensor initialization manifests are preserved.

AdamW, constant LR `1e-5`, weight decay `5e-5`, effective batch 32 (microbatch 2,
accumulation 16), gradient clipping 1; FP16 AMP model and FP32 Cartesian
reconstruction/loss. No early stopping or unequal update budgets. Validation and
resumable checkpoints every 500 successful updates. Nonfinite tensors/masks,
invalid gradients, and skipped AMP updates fail explicitly rather than counting
as completed updates.

Identical training membership and order; each variant consumed 320,000 samples.
Historical validation membership is 8,437 images, partitioned into 2,024 tuning
and 6,413 comparison images. Selection minimizes tuning pooled RMSE at update 0
and every 500 updates, with the earliest tie selected. Comparison is evaluated
after selection, not used to select checkpoints. The reference is evaluated
separately without training.

All models evaluate the same 73,206,939 valid tuning pixels and 238,518,945 valid
comparison pixels. Squared errors are pooled before taking the square root;
MAE and within-0.5 dB use the same outdoor-circle masks. Predictions are unclipped;
normalized error is multiplied by 87 for dB.

**39 focused/regression tests passed**, and all four full-size CUDA smoke runs
and completed-state resume checks passed. Post-run verification independently
loaded last and selected checkpoints and checked:

- Every AdamW parameter step equals 10,000; all optimizer/model tensors are finite.
- Nested checkpoint integrity, result seals, actual best/last hashes, and selection history agree.
- Consumed training permutation/cursor replays exactly and matches across variants.
- Every transferred tensor in last state, embedded best state, and disk best equals the reference.
- Active source and reference checkpoint hashes still match the recorded protocol.

CPU resume equivalence is tested. CUDA attention and `grid_sample` backward can
be nondeterministic; restoring all RNG/data/optimizer/scaler state does not promise
bitwise CUDA trajectories after interruption.

## Curves and compute

| Update | Parallel tuning RMSE dB | Axial attention | Large kernel | Axial Mamba |
|---|---:|---:|---:|---:|
| 0 | 12.767340 | 17.378475 | 15.360967 | 18.187770 |
| 1,000 | 4.698812 | 4.655256 | 4.974177 | 4.942403 |
| 2,500 | 4.418360 | 4.208723 | 4.398842 | 4.226164 |
| 5,000 | 4.095273 | 3.828795 | 3.982153 | 3.876802 |
| 7,500 | 3.766726 | 3.658401 | 3.786583 | 3.657414 |
| 10,000 | 3.587823 | 3.555322 | 3.680793 | 3.541998 |

All curves still improve at the final validation. The inherited LR may be
conservative for new contexts, and frozen-backbone compatibility may constrain
recovery; these runs cannot separate those effects.

| Model | Total parameters | Trainable parameters | Training seconds | Seconds/update | Variant wall seconds | Mean inference ms/batch | Median inference ms/batch |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reference | 4,020,741 | Not trained | Not applicable | Not applicable | Not separately recorded | 49.318 | 49.311 |
| Parallel | 4,020,741 | 3,183,360 | 32,684.565 | 3.268 | 34,489.900 | 49.214 | 49.167 |
| Axial attention | 4,090,885 | 3,253,504 | 34,679.950 | 3.468 | 36,516.979 | 52.429 | 51.946 |
| Large kernel | 2,554,821 | 1,717,440 | 32,042.554 | 3.204 | 33,678.363 | 44.058 | 43.977 |
| Axial Mamba | 3,089,541 | 2,252,160 | 34,826.042 | 3.483 | 36,612.667 | 50.927 | 50.925 |

There are 837,381 identical frozen backbone parameters in each model. These are
equal-update, not equal-parameter or equal-FLOP experiments. Large kernel is
smallest/fastest in this timing sample but has the highest error.

Inference is batch 2 on RTX 3090, 5 warm-ups excluded, 20 synchronized repetitions,
including FP16 model and FP32 Cartesian reconstruction. Data loading, host-to-device
transfer, checkpoint loading, and initial backbone transfer are excluded.
Timing blocks are not interleaved, so small differences should not be overinterpreted.
Runtime: PyTorch 2.10.0+cu130, CUDA 13.0, Python 3.13.5, Mamba 2.3.2.post1,
causal-conv1d 1.7.0; TF32 and cuDNN benchmarking disabled.

Retained training time sums to **134,233.111 seconds (37.29 hours)**; variant wall
time sums to **141,297.909 seconds (39.25 hours)**. These are active accounted
durations, not end-to-end calendar time. The first process exited without a Python
traceback after large-kernel update 8,380; no available OOM evidence explained it.
It resumed at saved update 8,000 and completed. The 380 unsaved updates were
replayed, not added to the retained 10,000-update budget. Replayed work and downtime
are excluded from retained timing. `summary.json` wall time (43,885.492 seconds)
covers only the final invocation; it is **not the full experiment runtime**.

## Artifacts and resume

WSL output directory:

```text
/home/apajovic/pl-terrain-prediction/output/polar-bottleneck-ablation-20261110-seed42-10k
```

Each variant has `initialization.json`, `config.json`, `curves.json`, sealed
`result.json`, selected raw `best.pth`, and resumable `last.pt`. Protocol, sealed
summary/reference metrics, and completion status are at the output root.

Exact initial/resume invocation from PowerShell:

```powershell
wsl.exe -d Debian --cd /home/apajovic/pl-terrain-prediction -- env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /home/apajovic/pl-terrain-prediction/.venv-polar-mamba-t210/bin/python /mnt/c/Users/apajovic/repos/pl-terrain-prediction/src/python/run_polar_bottleneck_ablation.py --output output/polar-bottleneck-ablation-20261110-seed42-10k
```

The command validates completed artifacts without retraining them. It refuses
changed source/protocol/runtime/reference identities and concurrent output ownership.
It does not extend the budget. No extra seeds, unfreezing, or further runs were
launched.

```text
SHA-256 identities
Reference best.pth:
  db57c8a78027237c473289097df4c747da67cfbb8b8efd0299f5ff6d0cb3e884
Protocol file:
  18367c0e6a71b8a6a993839792e4a1c8c5b93d541e701d17e550d95c94849ca7
Protocol semantic resume identity:
  1a60bd5e43c72776be4c86e0961971b65beec035faab136b18de5de5cec4d30e
Original validation filenames:
  c064006528b85c0962555de456d9521816a317d8d5937194485688af3e52ff67
Training filenames:
  4c39d8c0417b788d93e4a5d4f643ef0098d06e31b5624de7e6d558327c5cdc4c
Tuning filenames:
  fe7873fe33e5f56777aab5c8c8c1fc66523c5ec5aa88b6eab1b93790560be0b9
Comparison filenames:
  c39826171256ddfd2543b1e38865aa95840f60ed20bbaefb76daa1a8203f781c
Consumed order, identical in all four variants:
  05059676d8a5ce7b147e619a18b960f60370df6056105b69977f978e0c382b8b
Frozen backbone tensor state:
  01a10233ba2271c1675dafcac8805cb44d35505fb6e45807dc6942346fe11bb0

Parallel best.pth:
  100bfbfcbc3197e4cd5570571f484edb0086be4b08a21bb66c2d673fe751c97b
Parallel last.pt:
  94db605df3e80f4f07ec80c5df18d7fb5d2f2c71bf3eac52ca04ade362923667
Axial attention best.pth:
  10ec623c3f93efe5cab516583576efce7febba251544dc74c03fc11a2a338a95
Axial attention last.pt:
  00b92bd4ee125c071287d63bdd9054e92c384373529635c13a27ad9d269d2017
Large kernel best.pth:
  72f25d1bc78c6b0b59683956273e3dab9fd5894a2b4a85ab554f743f7f6730dc
Large kernel last.pt:
  b3516f013f6103216d7d2a3f819589578a7cb94bc9d6e42fe199cf9dafdc6e63
Axial Mamba best.pth:
  c8407d319632ce41cac6ed9e34bb4a1da38c4089877036a2cf9ee779bdea88fa
Axial Mamba last.pt:
  0b32c07c40cf8238a82c213fbb31c8220353d34ed4eadc24eeb821b542809e79
```

## Proposed follow-up, not launched

Axial Mamba and axial attention are both reasonable candidates for confirmation,
but their tiny separation is not a robust winner. A matched tuning-only
scratch-context LR/adaptation assessment and multiple seeds would help determine
whether the observed ordering persists. Joint decoder adaptation or end-to-end
training would answer a separate question and requires a separately agreed budget.
Historical overlap still prevents untouched-test generalization claims.
