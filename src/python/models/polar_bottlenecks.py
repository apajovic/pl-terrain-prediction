"""Shape-preserving alternatives for the frozen polar hybrid backbone."""

import math

import torch
from torch import nn

from .polar_hybrid import PolarAtrousConv2d
from .polar_transunet import _group_count


class PolarChannelMLP(nn.Module):
    def __init__(self, channels, ratio, dropout):
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(_group_count(channels), channels),
            nn.Conv2d(channels, channels * ratio, 1),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Conv2d(channels * ratio, channels, 1),
            nn.Dropout(float(dropout)),
        )

    def forward(self, x):
        return self.block(x)


class PolarAxisAttention(nn.Module):
    def __init__(self, channels, heads, dropout, angular):
        super().__init__()
        self.angular = angular
        self.heads = heads
        self.norm = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(
            channels, heads, dropout=float(dropout), batch_first=True
        )
        self.relative_projection = nn.Linear(2, heads, bias=False)
        nn.init.zeros_(self.relative_projection.weight)
        self.dropout = nn.Dropout(float(dropout))

    def relative_bias(self, length, device, dtype):
        positions = torch.arange(length, device=device, dtype=torch.float32)
        difference = positions[:, None] - positions[None, :]
        if self.angular:
            angle = difference * (2 * math.pi / length)
            features = torch.stack((angle.sin(), angle.cos()), dim=-1)
        else:
            distance = difference / max(1, length - 1)
            features = torch.stack((distance, distance.abs()), dim=-1)
        return self.relative_projection(features).permute(2, 0, 1).to(dtype=dtype)

    def forward(self, x):
        batch, channels, height, width = x.shape
        if self.angular:
            sequences = x.permute(0, 2, 3, 1).reshape(batch * height, width, channels)
        else:
            sequences = x.permute(0, 3, 2, 1).reshape(batch * width, height, channels)
        normalized = self.norm(sequences)
        length = sequences.shape[1]
        bias = self.relative_bias(length, x.device, normalized.dtype)
        bias = bias.unsqueeze(0).expand(len(sequences), -1, -1, -1)
        bias = bias.reshape(len(sequences) * self.heads, length, length)
        attended, _ = self.attention(
            normalized, normalized, normalized, attn_mask=bias, need_weights=False
        )
        sequences = sequences + self.dropout(attended)
        if self.angular:
            return sequences.reshape(batch, height, width, channels).permute(0, 3, 1, 2)
        return sequences.reshape(batch, width, height, channels).permute(0, 3, 2, 1)


class PolarAxialAttentionBlock(nn.Module):
    def __init__(self, channels, heads, ratio, dropout):
        super().__init__()
        self.local = nn.Sequential(
            nn.GroupNorm(_group_count(channels), channels),
            PolarAtrousConv2d(channels, channels, 3, groups=channels),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        self.radial = PolarAxisAttention(channels, heads, dropout, angular=False)
        self.angular = PolarAxisAttention(channels, heads, dropout, angular=True)
        self.mlp = PolarChannelMLP(channels, ratio, dropout)

    def forward(self, x):
        x = x + self.local(x)
        x = self.angular(self.radial(x))
        return x + self.mlp(x)


class PolarLargeKernelBlock(nn.Module):
    def __init__(self, channels, radial_kernel, angular_kernel, ratio, dropout):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.GroupNorm(_group_count(channels), channels),
            PolarAtrousConv2d(
                channels, channels, (radial_kernel, angular_kernel), groups=channels
            ),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        self.mlp = PolarChannelMLP(channels, ratio, dropout)

    def forward(self, x):
        x = x + self.spatial(x)
        return x + self.mlp(x)


def build_bottleneck(kind, channels, params):
    if kind not in {"axial_attention", "large_kernel", "axial_mamba"}:
        raise ValueError(f"Unknown replacement bottleneck: {kind}")
    if int(channels) < 1:
        raise ValueError("Bottleneck channels must be positive")
    depth = int(params.get("depth", 4))
    ratio = int(params.get("mlp_ratio", 3))
    dropout = float(params.get("dropout", 0.05))
    if depth < 1 or ratio < 1 or not 0 <= dropout < 1:
        raise ValueError("Invalid bottleneck depth, MLP ratio, or dropout")
    if kind == "axial_attention":
        heads = int(params.get("heads", 4))
        if heads < 1 or channels % heads:
            raise ValueError("Axial attention channels must be divisible by positive heads")
        return nn.Sequential(*[
            PolarAxialAttentionBlock(channels, heads, ratio, dropout) for _ in range(depth)
        ])
    if kind == "large_kernel":
        radial = int(params.get("radial_kernel", 11))
        angular = int(params.get("angular_kernel", 31))
        if radial < 1 or angular < 1 or radial % 2 == 0 or angular % 2 == 0:
            raise ValueError("Polar spatial kernels must be positive odd integers")
        return nn.Sequential(*[
            PolarLargeKernelBlock(channels, radial, angular, ratio, dropout)
            for _ in range(depth)
        ])
    from .polar_mamba import AxialPolarMambaBlock

    blocks = int(params.get("mamba_blocks", 2))
    d_state = int(params.get("d_state", 16))
    d_conv = int(params.get("d_conv", 4))
    expand = int(params.get("expand", 2))
    context = int(params.get("angular_context", 8))
    chunk = int(params.get("max_sequences_per_chunk", 2048))
    if min(blocks, d_state, d_conv, expand, chunk) < 1 or context < 0:
        raise ValueError("Invalid axial Mamba block/scan settings")
    return nn.Sequential(*[
        AxialPolarMambaBlock(
            channels, d_state=d_state, d_conv=d_conv, expand=expand,
            angular_context=context, max_sequences_per_chunk=chunk, dropout=dropout,
        )
        for _ in range(blocks)
    ])
