"""Shared local polar scaffold with causal radial Mamba or attention."""

import math

import torch
from torch import nn
import torch.nn.functional as F

from ..pathloss_rollout_v2.model import LocalBandNet


class CausalAttention(nn.Module):
    def __init__(self, channels, heads=4):
        super().__init__()
        if channels % heads:
            raise ValueError("Channels must be divisible by attention heads")
        self.heads, self.channels = heads, channels
        self.qkv = nn.Linear(channels, 3 * channels)
        self.output = nn.Linear(channels, channels)
        self.distance_bias = nn.Parameter(torch.zeros(heads))

    def forward(self, x):
        batch, steps, channels = x.shape
        qkv = self.qkv(x).reshape(batch, steps, 3, self.heads, channels // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        positions = torch.arange(steps, device=x.device)
        distance = positions[:, None] - positions[None, :]
        bias = self.distance_bias[:, None, None] * (distance.to(x.dtype) / 16)
        bias = bias.masked_fill(distance[None] < 0, -math.inf)
        result = F.scaled_dot_product_attention(q, k, v, attn_mask=bias[None])
        return self.output(result.transpose(1, 2).reshape(batch, steps, channels))


class CausalBandNet(LocalBandNet):
    def __init__(self, mixer, width=64, core=8, context_halo=12):
        super().__init__(False, width=width, core=core, context_halo=context_halo)
        del self.gru
        channels = 2 * width
        self.mixer_name = mixer
        self.mixer_norm = nn.LayerNorm(channels)
        if mixer == "attention":
            self.radial_mixer = CausalAttention(channels)
        elif mixer == "mamba":
            try:
                from mamba_ssm import Mamba
            except ImportError as error:
                raise ImportError("Causal Mamba requires the existing mamba-ssm CUDA environment") from error
            self.radial_mixer = Mamba(d_model=channels, d_state=16, d_conv=4, expand=1)
        else:
            raise ValueError("Mixer must be attention or mamba")
        self.angular_depthwise = nn.Conv1d(channels, channels, 3, groups=channels)
        self.angular_pointwise = nn.Conv1d(channels, channels, 1)

    def mix(self, summaries):
        # B x steps x channels x angles -> independent causal radial sequences.
        batch, steps, channels, angles = summaries.shape
        sequences = summaries.permute(0, 3, 1, 2).reshape(batch * angles, steps, channels)
        sequences = sequences + self.radial_mixer(self.mixer_norm(sequences))
        states = sequences.reshape(batch, angles, steps, channels).permute(0, 2, 3, 1)
        rings = states.reshape(batch * steps, channels, angles)
        rings = rings + self.angular_pointwise(F.gelu(self.angular_depthwise(F.pad(rings, (1, 1), mode="circular"))))
        return rings.reshape(batch, steps, channels, angles)

    def forward(self, inputs, stop_row=None):
        self.validate(inputs)
        radius = inputs.shape[-2] - 1
        stop = radius if stop_row is None else stop_row
        if not 0 < stop <= radius or stop % self.core:
            raise ValueError("Stop must be an aligned core boundary")
        batch, _, _, angles = inputs.shape
        windows, halo = [], self.context_halo
        for start in range(0, stop, self.core):
            lo, hi = max(0, start - halo), min(radius, start + self.core + halo)
            windows.append(F.pad(inputs[:, :, lo:hi], (0, 0, max(0, halo - start),
                                                       max(0, start + self.core + halo - radius))))
        steps = len(windows)
        windows = torch.stack(windows, dim=1).flatten(0, 1)
        feedback = inputs.new_zeros(batch * steps, self.halo, angles)
        local, features = self.encode(windows, feedback, feedback)
        core = features[:, :, halo:halo + self.core]
        summaries = self.summary(core.reshape(batch * steps, -1, angles // 2))
        summaries = summaries.reshape(batch, steps, 2 * self.width, angles // 2)
        hidden = self.mix(summaries).flatten(0, 1)
        prediction = self.decode(local, features, hidden)[:, :, halo:halo + self.core]
        prediction = prediction.reshape(batch, steps, 1, self.core, angles).permute(0, 2, 1, 3, 4)
        prediction = prediction.reshape(batch, 1, stop, angles)
        return torch.cat((prediction, prediction[:, :, -1:]), dim=2)
