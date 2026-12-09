"""Identical local context and decoder halos, with optional predicted feedback."""

import torch
import torch.nn.functional as F

from src.python.models.polar_transunet import PolarResidualBlock
from ..model import replace_spatial_normalization
from ..pathloss_rollout.model import PolarBandNet, RolloutState


class LocalBandNet(PolarBandNet):
    # Stem: 2 radial convolutions; down: 3; decoder/refine: 4. Radius = 9.
    receptive_radius = 9

    def __init__(self, use_feedback, width=64, core=8, context_halo=12, conditioned=False):
        super().__init__(multi_shot=True, width=width, core=core, halo=4)
        if context_halo < self.receptive_radius:
            raise ValueError("Context halo must cover the complete encoder-decoder receptive field")
        self.use_feedback, self.context_halo, self.conditioned = use_feedback, context_halo, conditioned
        if conditioned:
            self.stem = PolarResidualBlock(7 + 2 * self.halo, width)
            replace_spatial_normalization(self.stem)

    def validate(self, inputs):
        expected = 7 if self.conditioned else 5
        if inputs.ndim != 4 or inputs.shape[1] != expected or inputs.shape[-1] % 2:
            raise ValueError(f"Expected B x {expected} x radial_rows x even_angles")
        if (inputs.shape[-2] - 1) % self.core:
            raise ValueError("Disk radius must be divisible by core width")

    def encode(self, inputs, feedback, available):
        if not self.use_feedback:
            feedback, available = torch.zeros_like(feedback), torch.zeros_like(available)
        return super().encode(inputs, feedback, available)

    def rollout(self, inputs, state=None, stop_row=None):
        self.validate(inputs)
        radius = inputs.shape[-2] - 1
        stop = radius if stop_row is None else stop_row
        state = self.initial_state(inputs) if state is None else state
        if not state.next_row < stop <= radius or stop % self.core or state.next_row % self.core:
            raise ValueError("Continuation limits must be increasing aligned core boundaries")
        outputs, halo = [], self.context_halo
        for start in range(state.next_row, stop, self.core):
            lo, hi = max(0, start - halo), min(radius, start + self.core + halo)
            window = F.pad(inputs[:, :, lo:hi], (0, 0, max(0, halo - start),
                                                max(0, start + self.core + halo - radius)))
            local, features = self.encode(window, state.feedback, state.available)
            hidden = self.update(features[:, :, halo:halo + self.core], state.hidden)
            prediction = self.decode(local, features, hidden)[:, :, halo:halo + self.core]
            core_inputs = window[:, :, halo:halo + self.core]
            if self.conditioned:
                prediction = torch.where(core_inputs[:, 6:7].bool(), core_inputs[:, 5:6], prediction)
            valid = (core_inputs[:, 1:2] >= 1 - 1e-6) & (core_inputs[:, :1] <= 0)
            available = valid[:, 0, -self.halo:].to(prediction)
            state = RolloutState(hidden, prediction[:, 0, -self.halo:] * available,
                                 available, start + self.core)
            outputs.append(prediction)
        return torch.cat(outputs, 2), state
