"""Polar encoder-decoder with shared, outward radial recurrence."""

import math

import torch
from torch import nn
import torch.nn.functional as F

from src.python.models.polar_transunet import (
    PolarConv2d, PolarDecoderBlock, PolarResidualBlock,
)


class OutwardRadialGRU(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gru = nn.GRU(channels, channels, batch_first=True)
        self.angular_mix = PolarResidualBlock(channels, channels)

    def forward(self, features):
        batch, channels, radius, angles = features.shape
        rays = features.permute(0, 3, 2, 1).reshape(batch * angles, radius, channels)
        rays, _ = self.gru(rays)
        features = rays.reshape(batch, angles, radius, channels).permute(0, 3, 2, 1)
        return self.angular_mix(features)


class ChannelLayerNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, features):
        return self.norm(features.movedim(1, -1)).movedim(-1, 1)


def replace_spatial_normalization(module):
    for name, child in module.named_children():
        if isinstance(child, nn.GroupNorm):
            setattr(module, name, ChannelLayerNorm(child.num_channels))
        else:
            replace_spatial_normalization(child)


class CircularRadialConvGRU(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.input_mix = nn.Conv1d(channels, channels, 3, groups=channels)
        self.hidden_mix = nn.Conv1d(channels, channels, 3, groups=channels)
        self.input_gates = nn.Conv1d(channels, 3 * channels, 1)
        self.hidden_gates = nn.Conv1d(channels, 3 * channels, 1)
        self.angular_mix = PolarResidualBlock(channels, channels)

    def forward(self, features):
        batch, channels, radii, angles = features.shape
        rings = features.permute(0, 2, 1, 3).reshape(batch * radii, channels, angles)
        gates = self.input_gates(self.input_mix(F.pad(rings, (1, 1), mode="circular")))
        gates = gates.reshape(batch, radii, 3 * channels, angles)
        hidden = features.new_zeros(batch, channels, angles)
        states = []
        for ring in gates.unbind(1):
            recurrent = self.hidden_gates(self.hidden_mix(F.pad(hidden, (1, 1), mode="circular")))
            xr, xz, xn = ring.chunk(3, dim=1)
            hr, hz, hn = recurrent.chunk(3, dim=1)
            reset, update = torch.sigmoid(xr + hr), torch.sigmoid(xz + hz)
            candidate = torch.tanh(xn + reset * hn)
            hidden = (1 - update) * candidate + update * hidden
            states.append(hidden)
        return self.angular_mix(torch.stack(states, dim=2))


def distance_anchor_baseline(inputs, db_scale=87.0, ring_width=4):
    """Use known outdoor samples only; interpolate missing anchors around the circle."""
    known, mask = inputs[:, 1:2].float(), inputs[:, 2:3].bool()
    rows = torch.arange(inputs.shape[-2], device=inputs.device)[None, None, :, None]
    usable = mask & (inputs[:, :1] <= 0) & (inputs[:, 7:8] >= 1 - 1e-6) & (rows > 0)
    last = torch.where(usable, rows, 0).amax(-2, keepdim=True)
    weights = (usable & (rows > last - ring_width)).float()
    counts = weights.sum(-2)
    available = counts > 0
    if not available.any(-1).all():
        raise ValueError("Distance anchoring requires a valid outdoor known sample beyond the origin in every image")
    trend = (20 / db_scale) * torch.log10(rows.float().clamp_min(1))
    intercept = ((known + trend) * weights).sum(-2) / counts.clamp_min(1)
    angles = inputs.shape[-1]
    indices = torch.arange(3 * angles, device=inputs.device)[None, None]
    valid = available.repeat(1, 1, 3)
    left = torch.where(valid, indices, -1).cummax(-1).values[..., angles:2 * angles]
    right = torch.where(valid, indices, 3 * angles).flip(-1).cummin(-1).values.flip(-1)
    right = right[..., angles:2 * angles]
    centers = indices[..., angles:2 * angles]
    fraction = (centers - left).float() / (right - left).clamp_min(1)
    tiled = intercept.repeat(1, 1, 3)
    filled = tiled.gather(-1, left) * (1 - fraction) + tiled.gather(-1, right) * fraction
    smoothed = F.avg_pool1d(F.pad(filled, (1, 1), mode="circular"), 3, stride=1)
    return smoothed.unsqueeze(-2) - trend


class PolarCompletionNet(nn.Module):
    def __init__(self, base_channels=32, use_inner_prediction=True, use_radial_gru=True,
                 residual_prediction=False, normalization="group", relative_coordinates=False,
                 angular_recurrence=False, db_scale=87.0, anchor_ring_width=4):
        super().__init__()
        if base_channels < 4:
            raise ValueError("base_channels must be >= 4")
        if normalization not in ("group", "channel"):
            raise ValueError("Normalization must be group or channel")
        if residual_prediction and not use_inner_prediction:
            raise ValueError("Distance residual prediction requires inner conditioning")
        if angular_recurrence and not use_radial_gru:
            raise ValueError("Angular recurrence requires radial recurrence")
        if not math.isfinite(db_scale) or db_scale <= 0 or anchor_ring_width < 1:
            raise ValueError("Require a positive dB scale and anchor ring width")
        self.use_inner_prediction = use_inner_prediction
        self.residual_prediction = residual_prediction
        self.relative_coordinates = relative_coordinates
        self.db_scale, self.anchor_ring_width = db_scale, anchor_ring_width
        self.stem = PolarResidualBlock(8, base_channels)
        self.down1 = nn.Sequential(
            PolarConv2d(base_channels, base_channels * 2, stride=2),
            PolarResidualBlock(base_channels * 2, base_channels * 2),
        )
        self.down2 = nn.Sequential(
            PolarConv2d(base_channels * 2, base_channels * 4, stride=2),
            PolarResidualBlock(base_channels * 4, base_channels * 4),
        )
        recurrent = CircularRadialConvGRU if angular_recurrence else OutwardRadialGRU
        self.context = (
            recurrent(base_channels * 4) if use_radial_gru
            else PolarResidualBlock(base_channels * 4, base_channels * 4)
        )
        self.up1 = PolarDecoderBlock(base_channels * 4, base_channels * 2, base_channels * 2)
        self.up0 = PolarDecoderBlock(base_channels * 2, base_channels, base_channels)
        self.head = nn.Conv2d(base_channels, 1, 1)
        if normalization == "channel":
            replace_spatial_normalization(self)
        if residual_prediction:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def distance_baseline(self, inputs):
        return distance_anchor_baseline(inputs, self.db_scale, self.anchor_ring_width)

    def forward(self, inputs):
        if inputs.ndim != 4 or inputs.shape[1] != 8:
            raise ValueError("Expected B x 8 x radial_samples x angular_samples")
        known, mask = inputs[:, 1:2], inputs[:, 2:3]
        # Enforce the input contract even if the caller left values in unknown cells.
        context = torch.cat((inputs[:, :1], known * mask, inputs[:, 2:]), dim=1)
        if not self.use_inner_prediction:
            context = torch.cat((context[:, :1], torch.zeros_like(known), context[:, 2:]), dim=1)
        baseline = None
        if self.residual_prediction:
            baseline = self.distance_baseline(inputs)
            observed = mask * (inputs[:, :1] <= 0) * (inputs[:, 7:8] >= 1 - 1e-6)
            context = torch.cat((context[:, :1], (known - baseline) * observed, context[:, 2:]), dim=1)
        if self.relative_coordinates:
            known_radius = inputs[:, 3:4] - inputs[:, 4:5]
            if (known_radius <= 0).any():
                raise ValueError("Relative coordinates require a positive known radius")
            context = torch.cat((context[:, :3], inputs[:, 3:5] / known_radius, context[:, 5:]), dim=1)
        x0 = self.stem(context)
        x1 = self.down1(x0)
        x2 = self.context(self.down2(x1))
        predicted = self.head(self.up0(self.up1(x2, x1), x0))
        if baseline is not None:
            predicted = predicted.float() + baseline
        return torch.where(mask.bool(), known, predicted)
