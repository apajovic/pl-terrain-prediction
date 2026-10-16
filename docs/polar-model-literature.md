# Geometry-Aware Polar Models for Path-Loss Prediction

## Purpose

This document records the literature basis and design rationale for the
geometry-aware additions in:

- `src/python/models/polar_transunet.py`
- `src/python/models/polar_mamba.py`
- `src/python/polar_geometry.py`
- The geometry-aware loss in `src/python/train.py`

The complete Polar TransUNet and Polar Axial Mamba architectures are not direct
reimplementations of a single published model. They combine established ideas
from polar and cylindrical CNNs, coordinate-aware networks, Fourier positional
encoding, differentiable spatial transformations, axial modeling, visual state
space models, and knowledge distillation. Their integration for
transmitter-centered path-loss terrain prediction is the project-specific
contribution.

## Method overview

The models operate on a transmitter-centered polar image with tensor layout:

\[
x \in \mathbb{R}^{B \times C \times R \times \Theta},
\]

where \(R\) is radius and \(\Theta\) is angle. The main additions are:

1. Circular padding along the angular axis and non-periodic padding along the
   radial axis.
2. Explicit radius, \(\sin(\theta)\), and \(\cos(\theta)\) input channels.
3. Periodic Fourier positional features for transformer tokens.
4. Separate periodic angular and non-periodic radial Mamba scans.
5. Radius-aware polar error weighting.
6. Periodic gradient supervision across the \(0/2\pi\) seam.
7. Differentiable polar-to-Cartesian reconstruction.
8. Masked Cartesian supervision that excludes building interiors and pixels
   outside the representable circular region.
9. Optional teacher distillation from a larger model.

## Polar representation

### Motivation

For a transmitter located at the center of the image, polar coordinates align
the representation with important propagation structure:

- Distance from the transmitter becomes the radial coordinate.
- Direction from the transmitter becomes the angular coordinate.
- Distance-dependent attenuation becomes easier to represent along radial
  rays.
- Directional propagation shadows can be modeled along fixed angles.
- Rotating the environment around the transmitter becomes an angular shift.

This does not assume that path loss is radially symmetric. The model retains the
angular dimension and the complete transformed building geometry, allowing
different behavior in every direction.

### Literature

Polar Transformer Networks introduced differentiable conversion into polar
coordinates so that rotation and scale behavior could be represented as simpler
transformations for a downstream network [1]. CyCNN similarly mapped images
into polar coordinates and treated the angular dimension as cylindrical and
periodic [2]. Polar Coordinate CNNs provide additional precedent for adapting
convolutional processing to polar geometry [3].

RadioUNet established that U-Net-style models can estimate radio maps from
building maps, while also emphasizing that simple radially symmetric models are
insufficient in realistic built environments [4]. The present approach uses
polar coordinates as an inductive bias without imposing radial symmetry.

## Circular angular convolution

An unwrapped polar image has different boundary conditions on its two axes:

\[
x(r, 0) \equiv x(r, 2\pi),
\]

but the inner and outer radial boundaries are not equivalent.

`PolarConv2d` therefore applies:

- Circular padding along \(\Theta\).
- Replicated padding along \(R\).

This prevents the network from seeing artificial zeros between the first and
last angular columns. Cylindrical convolution in CyCNN is the closest direct
precedent for this treatment of the polar seam [2].

## Explicit polar coordinates

Conventional convolution is translation equivariant and does not inherently
know where a feature occurs. CoordConv showed that supplying explicit
coordinates can resolve tasks where absolute position matters [5].

The polar models concatenate:

\[
r,\quad \sin(\theta),\quad \cos(\theta)
\]

to the input. Sine and cosine encode angle without introducing a discontinuity
between \(0\) and \(2\pi\).

The transformer additionally receives:

\[
r,\quad \sin(\theta),\quad \cos(\theta),\quad
\sin(2\theta),\quad \cos(2\theta).
\]

This is a fixed, physically selected Fourier representation. Learnable Fourier
Features provide a broader precedent for Fourier-based multidimensional
positional encoding [6].

## Polar TransUNet

TransUNet combines convolutional feature extraction, a transformer bottleneck,
and U-Net skip decoding [7]. The compact polar variant preserves this general
structure while changing its geometric assumptions:

- A lightweight depthwise-separable polar encoder replaces the ResNet-50
  encoder.
- Angular convolution is periodic.
- Radius and angular coordinates are explicit.
- Transformer positions use periodic polar Fourier features.
- The decoder uses polar residual refinement.

The resulting model is substantially smaller than the original focused
TransUNet while optimizing the final Cartesian objective.

## Polar Axial Mamba

### Motivation

Flattening an \(R \times \Theta\) feature map into one row-major sequence creates
artificial neighbors:

- The final angle of one radius becomes adjacent to the first angle of the next
  radius.
- The first and final angles of the same radius are not directly adjacent.

The original Mamba paper introduced selective state space models with
linear-time sequence processing [8]. VMamba extended selective scanning to
multiple image traversal directions [9], while Mamba2D explicitly examined the
limitations of arbitrary one-dimensional rasterization for visual data [10].
Axial Attention provides the more general precedent for processing a
multidimensional tensor one semantic axis at a time [11].

### Project-specific adaptation

Each Polar Axial Mamba block contains:

1. A periodic bidirectional angular scan over sequences shaped as:

   \[
   (B R) \times \Theta \times C.
   \]

2. A non-periodic bidirectional radial scan over sequences shaped as:

   \[
   (B \Theta) \times R \times C.
   \]

3. A local polar convolution branch.

4. Learned fusion of angular, radial, and local features.

Wrapped context is appended to both ends of angular sequences before scanning.
Radial sequences are not wrapped because the transmitter origin and maximum
radius are distinct physical boundaries.

The use of Mamba along semantic polar axes, with periodic angular and
non-periodic radial behavior, is the main architecture-specific contribution.

## Geometry-aware objective

The training objective can be written as:

\[
\mathcal{L}
=
\lambda_p \mathcal{L}_{\text{polar}}
+ \lambda_1 \mathcal{L}_{1}
+ \lambda_g \mathcal{L}_{\text{gradient}}
+ \lambda_c \mathcal{L}_{\text{Cartesian}}
+ \lambda_d \mathcal{L}_{\text{distillation}}.
\]

### Polar and radial MSE

Uniform polar MSE is:

\[
\mathcal{L}_{\text{uniform}}
=
\frac{1}{N}
\sum_{r,\theta}
\left(\hat{y}_{r,\theta}-y_{r,\theta}\right)^2.
\]

Under a polar-to-Cartesian change of variables, the area element is:

\[
dA = r\,dr\,d\theta.
\]

Equal polar cells therefore do not represent equal Cartesian areas. The
radius-weighted term approximates the Jacobian:

\[
\mathcal{L}_{\text{radial}}
=
\frac{1}{N}
\sum_{r,\theta}
w(r)
\left(\hat{y}_{r,\theta}-y_{r,\theta}\right)^2,
\qquad w(r) \propto r.
\]

The implementation blends uniform and weighted errors:

\[
\mathcal{L}_{\text{polar}}
=
(1-\lambda_r)\mathcal{L}_{\text{uniform}}
+\lambda_r\mathcal{L}_{\text{radial}}.
\]

The polar-coordinate Jacobian is standard multivariable calculus [12]. The
normalized weighting and blend coefficient are project-specific engineering
choices.

### Periodic gradient loss

Gradient-difference loss was introduced to preserve spatial transitions that
ordinary MSE tends to blur [13]. The polar implementation compares:

- Neighboring angular gradients.
- The explicit last-to-first angular seam gradient.
- Neighboring radial gradients.

The seam term is:

\[
\left|
\left(\hat{y}_{r,0}-\hat{y}_{r,\Theta-1}\right)
-
\left(y_{r,0}-y_{r,\Theta-1}\right)
\right|.
\]

This is a periodic extension of gradient-difference loss, motivated jointly by
gradient supervision [13] and cylindrical angular topology [2].

### Differentiable Cartesian reconstruction

Spatial Transformer Networks established differentiable geometric resampling
using a sampling grid and bilinear interpolation [14]. Polar Transformer
Networks applied the same principle specifically to polar transformations [1].

For a Cartesian output location \((x,y)\), the wrapper computes:

\[
r = \sqrt{(x-c_x)^2+(y-c_y)^2},
\]

\[
\theta = \operatorname{atan2}(y-c_y,x-c_x),
\]

then samples the polar prediction using differentiable bilinear interpolation.
The first angular column is appended after the final column so interpolation
across the seam remains periodic.

This allows Cartesian error gradients to propagate through the wrapping
operation into the polar prediction and model parameters.

### Masked Cartesian loss

The final application metric is evaluated only where:

\[
M(x,y)
=
M_{\text{circle}}(x,y)
M_{\text{non-building}}(x,y).
\]

The loss is:

\[
\mathcal{L}_{\text{Cartesian}}
=
\frac{
\sum_{x,y}
M(x,y)
\left(\hat{y}_{x,y}-y_{x,y}\right)^2
}{
\sum_{x,y}M(x,y)
}.
\]

This excludes:

- Corners outside the maximum representable polar radius.
- Building interiors that are not part of the desired outdoor prediction
  metric.

The model must still use building geometry to predict outdoor attenuation,
shadowing, and diffraction. Masking building interiors does not make obstacle
geometry irrelevant.

Physics-based feature engineering for path-loss prediction has used features
such as free-space path loss, log distance, cumulative transmittance, and
validity masks [15]. This supports the broader principle of supplying
propagation-aware geometry rather than requiring the network to infer all
physical structure implicitly.

### Knowledge distillation

The compact model can be supervised by a larger trained TransUNet:

\[
\mathcal{L}_{\text{distillation}}
=
\left\|
\hat{y}_{\text{student}}
-
\hat{y}_{\text{teacher}}
\right\|_2^2.
\]

This follows the knowledge-distillation framework introduced by Hinton,
Vinyals, and Dean [16].

## Interpretation of polar and Cartesian metrics

Raw polar MSE and masked Cartesian MSE are not expected to rank models
identically.

Raw polar MSE:

- Gives equal weight to every polar cell.
- Overrepresents small Cartesian regions near the transmitter.
- Includes pixels later excluded by the Cartesian building mask.

Masked Cartesian MSE:

- Weights errors according to their final Cartesian area.
- Excludes invalid or application-irrelevant regions.
- Includes interpolation and reconstruction effects.

The compact Polar TransUNet currently has higher raw polar MSE but lower masked
Cartesian MSE than the older focused TransUNet. This is consistent with its
geometry-aware objective: it trades agreement with the stored unwrapped target
for improved accuracy in the final evaluated representation.

## Scope of the contribution

The following components are established:

- Polar image transformations.
- Cylindrical angular padding.
- Explicit coordinate channels.
- Fourier positional features.
- Transformer U-Nets.
- Selective state space models.
- Axial multidimensional processing.
- Differentiable geometric resampling.
- Gradient-difference loss.
- Knowledge distillation.

The project-specific contribution is their integration into a
transmitter-centered path-loss model, particularly:

- Periodic angular and non-periodic radial processing in one architecture.
- Polar Fourier coordinates selected for propagation geometry.
- Radius-weighted polar supervision combined with masked Cartesian
  supervision.
- Differentiable polar-to-Cartesian model selection.
- Polar-specific angular and radial Mamba branches.

A conservative academic description is:

> We introduce geometry-aware polar adaptations of TransUNet and Mamba for
> transmitter-centered path-loss prediction. The approach combines cylindrical
> angular processing, explicit polar coordinate features, periodic positional
> encoding, Jacobian-inspired radial weighting, differentiable Cartesian
> reconstruction loss, and masked outdoor-region supervision. The individual
> components are grounded in polar CNNs, CoordConv, Fourier positional
> encoding, spatial transformers, axial modeling, and visual state space
> models; their integration for path-loss terrain prediction is our
> contribution.

## References

1. Esteves, C., Allen-Blanchette, C., Zhou, X., and Daniilidis, K. **Polar
   Transformer Networks.** ICLR, 2018.
   <https://openreview.net/forum?id=HktRlUlAZ>

2. Altstidl, T., Srivastava, S., and Möller, T. **CyCNN: A Rotation Invariant
   CNN using Polar Mapping and Cylindrical Convolution Layers.** IJCNN, 2020.
   <https://arxiv.org/abs/2007.10588>

3. Cheng, X. et al. **Polar Coordinate Convolutional Neural Network.** IEEE
   Transactions on Neural Networks and Learning Systems.
   <https://ieeexplore.ieee.org/document/8802940>

4. Levie, R., Yapar, C., Kutyniok, G., and Caire, G. **RadioUNet: Fast Radio
   Map Estimation with Convolutional Neural Networks.** 2019.
   <https://arxiv.org/abs/1911.09002>

5. Liu, R. et al. **An Intriguing Failing of Convolutional Neural Networks and
   the CoordConv Solution.** NeurIPS, 2018.
   <https://arxiv.org/abs/1807.03247>

6. Li, Y. et al. **Learnable Fourier Features for Multi-Dimensional Spatial
   Positional Encoding.** NeurIPS, 2021.
   <https://proceedings.neurips.cc/paper/2021/hash/84c2d4860a0fc27bcf854c444fb8b400-Abstract.html>

7. Chen, J. et al. **TransUNet: Transformers Make Strong Encoders for Medical
   Image Segmentation.** 2021.
   <https://arxiv.org/abs/2102.04306>

8. Gu, A. and Dao, T. **Mamba: Linear-Time Sequence Modeling with Selective
   State Spaces.** 2023.
   <https://arxiv.org/abs/2312.00752>

9. Liu, Y. et al. **VMamba: Visual State Space Model.** NeurIPS, 2024.
   <https://arxiv.org/abs/2401.10166>

10. Li, S. et al. **Mamba2D: A Natively Multi-Dimensional State-Space Model for
    Vision Tasks.** 2024.
    <https://arxiv.org/abs/2412.16146>

11. Ho, J. et al. **Axial Attention in Multidimensional Transformers.** 2019.
    <https://arxiv.org/abs/1912.12180>

12. Arfken, G. B., Weber, H. J., and Harris, F. E. **Mathematical Methods for
    Physicists.** Curvilinear coordinates and coordinate Jacobians.

13. Mathieu, M., Couprie, C., and LeCun, Y. **Deep Multi-Scale Video Prediction
    Beyond Mean Square Error.** ICLR, 2016.
    <https://arxiv.org/abs/1511.05440>

14. Jaderberg, M., Simonyan, K., Zisserman, A., and Kavukcuoglu, K. **Spatial
    Transformer Networks.** NeurIPS, 2015.
    <https://papers.nips.cc/paper/5854-spatial-transformer-networks>

15. **U-Net for Indoor Pathloss Prediction from Sparse Measurements with
    Physics-Based Feature Engineering.**
    <https://openreview.net/forum?id=aHtCh4vone>

16. Hinton, G., Vinyals, O., and Dean, J. **Distilling the Knowledge in a
    Neural Network.** 2015.
    <https://arxiv.org/abs/1503.02531>

## Background books

- Rappaport, T. S. **Wireless Communications: Principles and Practice.**
  Large-scale path loss, shadowing, and diffraction.
- Bertoni, H. L. **Radio Propagation for Modern Wireless Systems.** Urban
  propagation, obstruction, reflection, and diffraction.
- Gonzalez, R. C. and Woods, R. E. **Digital Image Processing.** Geometric
  transformations, interpolation, resampling, and image boundaries.
- Arfken, G. B., Weber, H. J., and Harris, F. E. **Mathematical Methods for
  Physicists.** Polar and curvilinear coordinates and Jacobians.
