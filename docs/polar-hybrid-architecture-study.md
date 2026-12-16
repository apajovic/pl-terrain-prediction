# Polar Hybrid Architecture Study

## Objective

The goal is not to select one published network unchanged. Path-loss prediction
contains several subproblems, and different architecture families are suited to
different roles:

- Local obstacle geometry and sharp propagation boundaries.
- Multiscale shadows and diffraction regions.
- Long-range transmitter-to-receiver dependencies.
- Periodic angular topology and non-periodic radial topology.
- Reconstruction in the final Cartesian evaluation space.

The experiment should therefore select modules by role and combine them inside
one controlled polar encoder-decoder rather than compare monolithic model names.

## Task structure

For a transmitter-centered polar image:

\[
x \in \mathbb{R}^{B \times C \times R \times \Theta},
\]

the radial and angular axes have different semantics:

- \(R\) represents distance from the transmitter and has distinct inner and
  outer boundaries.
- \(\Theta\) represents direction and is periodic:

\[
x(r, 0) \equiv x(r, 2\pi).
\]

An appropriate model needs strong local processing, a large effective receptive
field, long-range context, and correct boundary conditions.

## What each architecture family contributes

### Residual U-Net / CNN

Best suited for:

- Local building edges.
- Narrow gaps and corners.
- Fine attenuation transitions.
- Stable optimization with moderate data.
- Efficient training and deployment.

Weakness:

- Long-range relationships are represented only indirectly through depth,
  downsampling, and the bottleneck.

Use in the hybrid:

- Stem, encoder stages, decoder refinement, and skip connections.

### PMNet-style dilated encoder

Best suited for:

- Large propagation shadows.
- Multiscale obstacle influence.
- Increasing receptive field without excessive downsampling.
- Data-efficient path-loss prediction.

Weakness:

- Ordinary PMNet dilation assumes both image axes have identical geometry.
- Isotropic dilation alone does not distinguish radial and angular context.

Use in the hybrid:

- Residual dilated encoder blocks.
- Polar ASPP with separate radial, angular, mixed, and local branches.

### Transformer

Best suited for:

- Global content-dependent interactions.
- Direct communication between any two bottleneck locations.
- Cross-axis interactions between radius and angle.
- Long-range context at a spatially reduced resolution.

Weakness:

- Full-resolution attention is expensive.
- A pure transformer has a weaker local spatial prior than a CNN.
- It may be unnecessarily data-hungry for binary terrain inputs.

Use in the hybrid:

- A bounded global mixer only at the downsampled bottleneck.
- Polar Fourier positions based on radius and angular harmonics.

### Axial Mamba

Best suited for:

- Long dependencies along radial transmitter-to-receiver rays.
- Long dependencies around angular rings.
- Linear sequence scaling when feature maps remain relatively large.

Weakness:

- External compiled CUDA dependency.
- More difficult training and deployment environment.
- Axis-separated scans require repeated blocks to mix information jointly
  across both axes.
- Benefits over CNNs and attention are not yet established for this dataset.

Use in the hybrid:

- An interchangeable global mixer.
- Potentially at a higher-resolution stage where full attention is expensive.

### ASPP

Best suited for:

- Simultaneous local and medium-range receptive fields.
- Propagation structures with different spatial extents.
- Preserving convolutional spatial priors.

Weakness:

- Standard ASPP uses isotropic rectangular dilation.
- Global average pooling loses spatial arrangement.

Use in the hybrid:

- A Polar ASPP branch parallel to the global mixer.

## Best-of-all-worlds architecture

The proposed model is:

```text
Building map
    |
    +-- radius, sin(theta), cos(theta)
    |
Polar residual/dilated encoder
    |
    +------------------------+
    |                        |
Polar ASPP              Global mixer
local/radial/           transformer or
angular/mixed           axial Mamba
context                      |
    +----------- fusion -----+
                |
Polar U-Net decoder with skips
                |
Unwrapped path-loss prediction
                |
Differentiable Cartesian wrapping
                |
Masked Cartesian supervision
```

The architecture deliberately keeps local and global processing separate:

- The encoder learns obstacle geometry.
- Polar ASPP models multiscale propagation.
- The global mixer models distant interactions.
- The decoder reconstructs detail from skip features.
- Geometry-aware losses select the result in the application space.

## Polar encoder

The controlled model uses four stages with configurable widths and depths.

Recommended compact starting point:

```text
widths: [32, 64, 128, 192]
depths: [1, 1, 2, 2]
output stride: 8
normalization: GroupNorm
```

Two encoder block types are compared.

### Residual encoder

Uses lightweight depthwise-separable `PolarResidualBlock` modules. This is the
lowest-cost baseline and resembles the successful Compact Polar TransUNet
encoder.

### Dilated encoder

Uses PMNet-inspired bottleneck residual blocks:

```text
1x1 reduction
polar atrous 3x3 convolution
1x1 expansion
residual connection
```

Dilation increases in deeper stages while maintaining circular angular and
replicated radial padding.

## Polar ASPP

The Polar ASPP receives the deepest encoder feature map and evaluates:

```text
pointwise branch:  1x1
local branch:      dilation (1, 1)
radial branch:     dilation (d, 1)
angular branch:    dilation (1, d)
mixed branch:      dilation (d, d)
global branch:     adaptive average pooling
```

Angular dilation uses circular padding. Radial dilation uses replicated
padding. The concatenated features are projected back to the bottleneck width.

This decomposition tests whether path-loss fields benefit more from along-ray,
around-ring, or mixed context.

## Transformer global mixer

At output stride 8, a 256x256 training image produces a 32x32 bottleneck, or
1,024 tokens. Global attention is therefore bounded and practical.

The transformer uses:

\[
r,\ \sin(\theta),\ \cos(\theta),\
\sin(2\theta),\ \cos(2\theta)
\]

as positional features. It is intentionally small:

```text
hidden width: bottleneck width
layers: 2 initially
heads: 4
MLP ratio: 2
```

The transformer is tested both alone and in parallel with Polar ASPP.

## Axial Mamba global mixer

The Mamba mixer performs:

```text
periodic bidirectional angular scans
non-periodic bidirectional radial scans
local polar convolution
feature fusion
```

At the bottleneck, each axial sequence has length 32. This is a fair first
comparison but may not expose Mamba's scaling advantage. If it wins or is close,
a later experiment should place one shallow axial Mamba block at the 64x64
stage, where global attention is more expensive and sequence length is larger.

## Context fusion

The context module always retains the original encoder feature. Enabled
branches are concatenated:

\[
F =
\operatorname{Project}
\left[
F_{\text{input}},
F_{\text{ASPP}},
F_{\text{global}}
\right].
\]

This prevents an experimental branch from completely discarding the strong
convolutional representation and keeps branch comparisons structurally
consistent.

## Decoder

All module experiments use the same decoder:

- Bilinear upsampling.
- Skip concatenation.
- 1x1 channel projection.
- Polar residual refinement.
- One-channel path-loss output.

Keeping the decoder fixed isolates encoder and bottleneck contributions.

## Geometry-aware training

Every experiment uses the same objective:

\[
\mathcal{L}
=
\lambda_p\mathcal{L}_{\text{polar}}
+\lambda_1\mathcal{L}_{1}
+\lambda_g\mathcal{L}_{\text{periodic-gradient}}
+\lambda_c\mathcal{L}_{\text{masked-Cartesian}}.
\]

Teacher distillation is disabled during module selection because it can conceal
whether a module independently learns a better representation. Distillation is
tested only after selecting the strongest architecture.

## Short module experiment matrix

| ID | Encoder | Multiscale context | Global mixer | Question |
|---|---|---|---|---|
| `residual_baseline` | Residual | None | None | How strong is the fixed polar U-Net scaffold? |
| `dilated_encoder` | Dilated | None | None | Does PMNet-style dilation improve the encoder? |
| `polar_aspp` | Dilated | Polar ASPP | None | Does anisotropic multiscale context help? |
| `transformer_only` | Dilated | None | Transformer | Does bounded global attention help without ASPP? |
| `aspp_transformer` | Dilated | Polar ASPP | Transformer | Do multiscale CNN and global attention complement each other? |
| `mamba_only` | Dilated | None | Axial Mamba | Does axial state-space mixing beat attention? |
| `aspp_mamba` | Dilated | Polar ASPP | Axial Mamba | Does Mamba complement multiscale convolution? |

The matrix changes one module at a time where possible. All trials share:

- Identical deterministic data subset and split.
- Identical loss.
- Identical decoder.
- Identical widths and depths.
- Identical optimizer and schedule.
- Identical epoch and sample budget.
- No pruning.
- No distillation.

## Short-run protocol

Initial screening:

```text
samples: 2,048
epochs: 8
batch size: 8
selection metric: masked Cartesian MSE
precision: AMP FP16
```

The runner stores a full checkpoint per combination and resumes interrupted
runs. It writes results after every combination and produces a best full-data
configuration.

Reported metrics:

- Best masked Cartesian MSE.
- Final masked Cartesian MSE.
- Final raw polar MSE.
- Trainable parameter count.
- Peak allocated and reserved GPU memory.
- Total elapsed time and seconds per epoch.

## Decision process

The short matrix is a screening experiment, not final evidence. A module
combination advances only if it:

1. Improves masked Cartesian MSE consistently over the nearest ablation.
2. Does not introduce disproportionate memory or runtime cost.
3. Produces finite, stable training without special-case intervention.

The strongest two combinations should then be rerun:

- On the complete dataset.
- With matched optimizer-step budgets.
- Across at least three seeds.
- With a small learning-rate sweep.

If two models differ by less than expected seed variance, choose the simpler and
faster model.

## Expected outcomes

Working hypotheses:

1. The dilated encoder should outperform the residual baseline on large shadow
   structures.
2. Polar ASPP should improve multiscale context at low computational risk.
3. ASPP plus transformer is the most likely best first hybrid because the
   branches solve complementary problems.
4. Axial Mamba has a higher research ceiling but also higher implementation and
   optimization risk.
5. Distillation should be applied only after selecting the architecture.

These are hypotheses to test, not assumed conclusions.

## Long-term architecture

If the experiments support each component, the eventual model may use:

```text
Polar dilated residual encoder
    |
64x64 shallow axial Mamba block
    |
32x32 Polar ASPP + transformer
    |
gated context fusion
    |
lightweight polar decoder
```

This combines:

- CNN spatial priors.
- PMNet multiscale receptive fields.
- Mamba's efficient axial long-range processing.
- Transformer's direct cross-axis global interaction.
- Polar topology and Cartesian model selection.

It should only be built after simpler module experiments demonstrate that each
added component contributes independently.
