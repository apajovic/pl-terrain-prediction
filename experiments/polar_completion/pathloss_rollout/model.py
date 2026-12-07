"""Parameter-matched full-map and stateful band decoders, without physical priors."""

from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F

from src.python.models.polar_transunet import PolarConv2d, PolarResidualBlock
from ..model import replace_spatial_normalization


class AngularGRUCell(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.x_mix = nn.Conv1d(channels, channels, 3, groups=channels)
        self.h_mix = nn.Conv1d(channels, channels, 3, groups=channels)
        self.x_gates = nn.Conv1d(channels, 3 * channels, 1)
        self.h_gates = nn.Conv1d(channels, 3 * channels, 1)

    def forward(self, inputs, hidden):
        xr, xz, xn = self.x_gates(self.x_mix(F.pad(inputs, (1, 1), mode="circular"))).chunk(3, 1)
        hr, hz, hn = self.h_gates(self.h_mix(F.pad(hidden, (1, 1), mode="circular"))).chunk(3, 1)
        reset, update = torch.sigmoid(xr + hr), torch.sigmoid(xz + hz)
        return (1 - update) * torch.tanh(xn + reset * hn) + update * hidden


@dataclass
class RolloutState:
    hidden: torch.Tensor
    feedback: torch.Tensor
    available: torch.Tensor
    next_row: int


def periodic_upsample(features, size):
    rows, angles = size
    periodic = features.repeat(1, 1, 1, 3)
    scaled = F.interpolate(periodic, size=(rows, 3 * angles), mode="bilinear", align_corners=False)
    return scaled[:, :, :, angles:2 * angles]


class PolarBandNet(nn.Module):
    def __init__(self, multi_shot, width=64, core=8, halo=4):
        super().__init__()
        self.multi_shot, self.core, self.halo, self.width = multi_shot, core, halo, width
        self.stem = PolarResidualBlock(5 + 2 * halo, width)
        self.down = nn.Sequential(
            PolarConv2d(width, 2 * width, stride=(1, 2)),
            PolarResidualBlock(2 * width, 2 * width),
        )
        self.summary = nn.Conv1d(core * 2 * width, 2 * width, 1)
        self.gru = AngularGRUCell(2 * width)
        self.decoder = PolarResidualBlock(4 * width, 2 * width)
        self.refine = PolarResidualBlock(3 * width, width)
        self.head = nn.Conv2d(width, 1, 1)
        replace_spatial_normalization(self)

    def encode(self, inputs, feedback, available):
        history = torch.cat((feedback, available), 1)
        history = history[:, :, None].expand(-1, -1, inputs.shape[-2], -1)
        local = self.stem(torch.cat((inputs, history), 1))
        return local, self.down(local)

    def update(self, features, hidden):
        batch, channels, rows, angles = features.shape
        if rows != self.core:
            raise ValueError("Recurrent summary requires one complete core")
        ordered = features.reshape(batch, channels * rows, angles)
        return self.gru(self.summary(ordered), hidden)

    def decode(self, local, features, hidden):
        context = hidden[:, :, None].expand(-1, -1, features.shape[-2], -1)
        decoded = self.decoder(torch.cat((features, context), 1))
        decoded = periodic_upsample(decoded, local.shape[-2:])
        return self.head(self.refine(torch.cat((local, decoded), 1)))

    def initial_state(self, inputs):
        batch, _, _, angles = inputs.shape
        return RolloutState(
            inputs.new_zeros(batch, 2 * self.width, angles // 2),
            inputs.new_zeros(batch, self.halo, angles),
            inputs.new_zeros(batch, self.halo, angles), 0,
        )

    def validate(self, inputs):
        if inputs.ndim != 4 or inputs.shape[1] != 5 or inputs.shape[-1] % 2:
            raise ValueError("Expected B x 5 x radial_rows x even_angles")
        if (inputs.shape[-2] - 1) % self.core:
            raise ValueError("Disk radius must be divisible by core width")

    def rollout(self, inputs, state=None, stop_row=None):
        self.validate(inputs)
        if not self.multi_shot:
            raise ValueError("State continuation is only defined for the multi-shot model")
        radius = inputs.shape[-2] - 1
        stop = radius if stop_row is None else stop_row
        state = self.initial_state(inputs) if state is None else state
        if not state.next_row < stop <= radius or stop % self.core or state.next_row % self.core:
            raise ValueError("Continuation limits must be increasing aligned core boundaries")
        outputs = []
        for start in range(state.next_row, stop, self.core):
            lo, hi = max(0, start - self.halo), min(radius, start + self.core + self.halo)
            window = F.pad(inputs[:, :, lo:hi], (0, 0, max(0, self.halo - start),
                                                max(0, start + self.core + self.halo - radius)))
            local, features = self.encode(window, state.feedback, state.available)
            local = local[:, :, self.halo:self.halo + self.core]
            features = features[:, :, self.halo:self.halo + self.core]
            hidden = self.update(features, state.hidden)
            prediction = self.decode(local, features, hidden)
            valid = window[:, 1:2, self.halo:self.halo + self.core] >= 1 - 1e-6
            valid = valid & (window[:, :1, self.halo:self.halo + self.core] <= 0)
            available = valid[:, 0, -self.halo:].to(prediction)
            state = RolloutState(hidden, prediction[:, 0, -self.halo:] * available,
                                 available, start + self.core)
            outputs.append(prediction)
        return torch.cat(outputs, 2), state

    def forward(self, inputs):
        self.validate(inputs)
        radius = inputs.shape[-2] - 1
        if self.multi_shot:
            prediction, _ = self.rollout(inputs)
        else:
            state = self.initial_state(inputs)
            local, features = self.encode(inputs[:, :, :radius], state.feedback, state.available)
            hidden, states = state.hidden, []
            for start in range(0, radius, self.core):
                hidden = self.update(features[:, :, start:start + self.core], hidden)
                states.append(hidden[:, :, None].expand(-1, -1, self.core, -1))
            context = torch.cat(states, 2)
            decoded = self.decoder(torch.cat((features, context), 1))
            decoded = periodic_upsample(decoded, local.shape[-2:])
            prediction = self.head(self.refine(torch.cat((local, decoded), 1)))
        # The unscored outer endpoint supplies Cartesian interpolation support.
        return torch.cat((prediction, prediction[:, :, -1:]), 2)
