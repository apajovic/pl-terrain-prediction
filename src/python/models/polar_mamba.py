import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .polar_transunet import PolarConv2d, PolarResidualBlock, _group_count

try:
    from mamba_ssm import Mamba
except ImportError:
    Mamba = None


class AxialPolarMambaBlock(nn.Module):
    def __init__(
        self,
        channels,
        d_state=16,
        d_conv=4,
        expand=2,
        angular_context=8,
        max_sequences_per_chunk=2048,
        dropout=0.0,
    ):
        super().__init__()
        if Mamba is None:
            raise ImportError(
                "Polar Mamba requires mamba-ssm. Install the dependencies from "
                "requirements-mamba.txt in a CUDA environment."
            )

        self.channels = int(channels)
        self.angular_context = int(angular_context)
        self.max_sequences_per_chunk = int(max_sequences_per_chunk)
        self.pre_norm = nn.LayerNorm(self.channels)
        self.angular_mamba = Mamba(
            d_model=self.channels,
            d_state=int(d_state),
            d_conv=int(d_conv),
            expand=int(expand),
        )
        self.radial_mamba = Mamba(
            d_model=self.channels,
            d_state=int(d_state),
            d_conv=int(d_conv),
            expand=int(expand),
        )
        self.global_projection = nn.Sequential(
            nn.Conv2d(self.channels * 2, self.channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(self.channels), self.channels),
            nn.GELU(),
        )
        self.local_branch = PolarResidualBlock(self.channels, self.channels)
        self.fusion = nn.Sequential(
            nn.Conv2d(self.channels * 2, self.channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(self.channels), self.channels),
            nn.GELU(),
            nn.Dropout2d(float(dropout)),
        )

    def _run_bidirectional(self, module, sequences):
        outputs = []
        chunk_size = max(1, self.max_sequences_per_chunk)
        for sequence_chunk in sequences.split(chunk_size, dim=0):
            forward = module(sequence_chunk)
            backward = module(sequence_chunk.flip(1)).flip(1)
            outputs.append(0.5 * (forward + backward))
        return torch.cat(outputs, dim=0)

    def _angular_scan(self, x):
        batch, height, width, channels = x.shape
        sequences = x.reshape(batch * height, width, channels)
        context = min(self.angular_context, max(0, width - 1))
        if context:
            sequences = torch.cat(
                [sequences[:, -context:], sequences, sequences[:, :context]],
                dim=1,
            )
        sequences = self._run_bidirectional(self.angular_mamba, sequences)
        if context:
            sequences = sequences[:, context:-context]
        return sequences.reshape(batch, height, width, channels)

    def _radial_scan(self, x):
        batch, height, width, channels = x.shape
        sequences = x.permute(0, 2, 1, 3).reshape(
            batch * width, height, channels
        )
        sequences = self._run_bidirectional(self.radial_mamba, sequences)
        return sequences.reshape(batch, width, height, channels).permute(0, 2, 1, 3)

    def forward(self, x):
        normalized = self.pre_norm(x.permute(0, 2, 3, 1).contiguous())
        angular = self._angular_scan(normalized)
        radial = self._radial_scan(normalized)
        global_features = torch.cat([angular, radial], dim=-1)
        global_features = self.global_projection(
            global_features.permute(0, 3, 1, 2).contiguous()
        )
        local_features = self.local_branch(x)
        update = self.fusion(torch.cat([global_features, local_features], dim=1))
        return x + update


class PolarMambaDownsample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Sequential(
            PolarConv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=2,
                bias=False,
            ),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.GELU(),
        )

    def forward(self, x):
        return self.downsample(x)


class PolarMambaDecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels, block_factory):
        super().__init__()
        self.project = nn.Sequential(
            nn.Conv2d(
                in_channels + skip_channels,
                out_channels,
                kernel_size=1,
                bias=False,
            ),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.GELU(),
        )
        self.refine = block_factory(out_channels)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = self.project(torch.cat([x, skip], dim=1))
        return self.refine(x)


class PolarAxialMambaUNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        params = config.get("model.params", {}) or {}
        input_channels = int(params.get("input_channels", 1))
        dims = [int(value) for value in params.get("dims", [32, 64, 96, 128])]
        depths = [int(value) for value in params.get("depths", [1, 1, 2, 2])]
        decoder_depths = [
            int(value) for value in params.get("decoder_depths", [1, 1, 1])
        ]
        if len(dims) != 4 or len(depths) != 4 or len(decoder_depths) != 3:
            raise ValueError(
                "Polar Mamba requires four dims/depths and three decoder_depths"
            )

        block_options = {
            "d_state": int(params.get("ssm_d_state", 16)),
            "d_conv": int(params.get("ssm_d_conv", 4)),
            "expand": int(params.get("ssm_expand", 2)),
            "angular_context": int(params.get("angular_context", 8)),
            "max_sequences_per_chunk": int(
                params.get("max_sequences_per_chunk", 2048)
            ),
            "dropout": float(params.get("dropout_rate", 0.0)),
        }
        self.use_checkpoint = bool(params.get("gradient_checkpointing", False))

        def make_block(channels):
            return AxialPolarMambaBlock(channels, **block_options)

        self.stem = nn.Sequential(
            PolarConv2d(
                input_channels + 3,
                dims[0],
                kernel_size=3,
                bias=False,
            ),
            nn.GroupNorm(_group_count(dims[0]), dims[0]),
            nn.GELU(),
            PolarResidualBlock(dims[0], dims[0]),
        )
        self.encoder_stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for index, (channels, depth) in enumerate(zip(dims, depths)):
            self.encoder_stages.append(
                nn.ModuleList([make_block(channels) for _ in range(depth)])
            )
            if index < len(dims) - 1:
                self.downsamples.append(
                    PolarMambaDownsample(channels, dims[index + 1])
                )

        self.bottleneck = make_block(dims[-1])

        decoder_channels = list(reversed(dims))
        self.decoder_stages = nn.ModuleList()
        for index, depth in enumerate(decoder_depths):
            blocks = [
                PolarMambaDecoderBlock(
                    decoder_channels[index],
                    decoder_channels[index + 1],
                    decoder_channels[index + 1],
                    make_block,
                )
            ]
            blocks.extend(
                make_block(decoder_channels[index + 1])
                for _ in range(max(0, depth - 1))
            )
            self.decoder_stages.append(nn.ModuleList(blocks))

        self.head = nn.Conv2d(dims[0], 1, kernel_size=1)

    @staticmethod
    def _coordinate_features(x):
        _, _, height, width = x.shape
        radius = torch.linspace(0.0, 1.0, height, device=x.device, dtype=x.dtype)
        theta = torch.arange(width, device=x.device, dtype=x.dtype)
        theta = theta * (2.0 * math.pi / width)
        radius = radius.view(1, 1, height, 1).expand(1, 1, height, width)
        sin_theta = torch.sin(theta).view(1, 1, 1, width).expand(
            1, 1, height, width
        )
        cos_theta = torch.cos(theta).view(1, 1, 1, width).expand(
            1, 1, height, width
        )
        return torch.cat([radius, sin_theta, cos_theta], dim=1)

    def _run_block(self, block, *inputs):
        if self.use_checkpoint and self.training:
            return checkpoint(block, *inputs, use_reentrant=False)
        return block(*inputs)

    def _run_stage(self, stage, x):
        for block in stage:
            x = self._run_block(block, x)
        return x

    def forward(self, x):
        coordinates = self._coordinate_features(x).expand(x.shape[0], -1, -1, -1)
        x = self.stem(torch.cat([x, coordinates], dim=1))

        skips = []
        for index, stage in enumerate(self.encoder_stages):
            x = self._run_stage(stage, x)
            skips.append(x)
            if index < len(self.downsamples):
                x = self.downsamples[index](x)

        x = self._run_block(self.bottleneck, x)
        skips.pop()
        for stage in self.decoder_stages:
            x = self._run_block(stage[0], x, skips.pop())
            for block in stage[1:]:
                x = self._run_block(block, x)
        return self.head(x)
