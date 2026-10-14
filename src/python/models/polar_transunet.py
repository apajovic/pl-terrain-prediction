import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class PolarConv2d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        groups=1,
        bias=False,
    ):
        super().__init__()
        padding = kernel_size // 2
        self.padding = padding
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=0,
            groups=groups,
            bias=bias,
        )

    def forward(self, x):
        if self.padding:
            x = F.pad(x, (self.padding, self.padding, 0, 0), mode="circular")
            x = F.pad(x, (0, 0, self.padding, self.padding), mode="replicate")
        return self.conv(x)


class PolarResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.project = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.block = nn.Sequential(
            PolarConv2d(in_channels, in_channels, groups=in_channels),
            nn.GroupNorm(_group_count(in_channels), in_channels),
            nn.GELU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.GELU(),
            PolarConv2d(out_channels, out_channels, groups=out_channels),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(out_channels), out_channels),
        )

    def forward(self, x):
        return F.gelu(self.block(x) + self.project(x))


class PolarDownsample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.GELU(),
        )

    def forward(self, x):
        return self.downsample(x)


class PolarDecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.project = nn.Conv2d(
            in_channels + skip_channels, out_channels, kernel_size=1, bias=False
        )
        self.refine = PolarResidualBlock(out_channels, out_channels)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.refine(self.project(x))


def _group_count(channels):
    for groups in (16, 8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class CompactPolarTransUNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        params = config.get("model.params", {}) or {}
        input_channels = int(params.get("input_channels", 1))
        base_channels = int(params.get("base_channels", 32))
        hidden_size = int(params.get("hidden_size", 192))
        num_layers = int(params.get("num_layers", 6))
        num_heads = int(params.get("num_heads", 4))
        mlp_dim = int(params.get("mlp_dim", hidden_size * 2))
        patch_size = int(params.get("patch_size", 4))
        dropout = float(params.get("dropout_rate", 0.05))
        decoder_channels = list(
            params.get(
                "decoder_channels",
                [base_channels * 4, base_channels * 2, base_channels, base_channels // 2],
            )
        )
        self.use_checkpoint = bool(params.get("gradient_checkpointing", False))

        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        if len(decoder_channels) != 4:
            raise ValueError("decoder_channels must contain four values")

        self.coordinate_channels = 3
        encoder_channels = [
            base_channels,
            base_channels * 2,
            base_channels * 4,
        ]
        self.stem = PolarResidualBlock(
            input_channels + self.coordinate_channels, encoder_channels[0]
        )
        self.down1 = PolarDownsample(encoder_channels[0], encoder_channels[1])
        self.encoder1 = PolarResidualBlock(encoder_channels[1], encoder_channels[1])
        self.down2 = PolarDownsample(encoder_channels[1], encoder_channels[2])
        self.encoder2 = PolarResidualBlock(encoder_channels[2], encoder_channels[2])

        self.patch_embed = nn.Conv2d(
            encoder_channels[2],
            hidden_size,
            kernel_size=patch_size,
            stride=patch_size,
            bias=False,
        )
        self.position_projection = nn.Sequential(
            nn.Linear(5, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=mlp_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(hidden_size),
            enable_nested_tensor=False,
        )

        self.bottleneck = nn.Sequential(
            nn.Conv2d(hidden_size, decoder_channels[0], kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(decoder_channels[0]), decoder_channels[0]),
            nn.GELU(),
        )
        self.decoder2 = PolarDecoderBlock(
            decoder_channels[0], encoder_channels[2], decoder_channels[1]
        )
        self.decoder1 = PolarDecoderBlock(
            decoder_channels[1], encoder_channels[1], decoder_channels[2]
        )
        self.decoder0 = PolarDecoderBlock(
            decoder_channels[2], encoder_channels[0], decoder_channels[3]
        )
        self.head = nn.Conv2d(decoder_channels[3], 1, kernel_size=1)

    @staticmethod
    def _coordinate_features(x):
        _, _, height, width = x.shape
        radius = torch.linspace(0.0, 1.0, height, device=x.device, dtype=x.dtype)
        theta = torch.arange(width, device=x.device, dtype=x.dtype)
        theta = theta * (2.0 * math.pi / width)
        radius = radius.view(1, 1, height, 1).expand(1, 1, height, width)
        sin_theta = torch.sin(theta).view(1, 1, 1, width).expand(1, 1, height, width)
        cos_theta = torch.cos(theta).view(1, 1, 1, width).expand(1, 1, height, width)
        return torch.cat([radius, sin_theta, cos_theta], dim=1)

    def _token_positions(self, height, width, device, dtype):
        radius = torch.linspace(0.0, 1.0, height, device=device, dtype=dtype)
        theta = torch.arange(width, device=device, dtype=dtype)
        theta = theta * (2.0 * math.pi / width)
        rr, tt = torch.meshgrid(radius, theta, indexing="ij")
        features = torch.stack(
            [rr, torch.sin(tt), torch.cos(tt), torch.sin(2 * tt), torch.cos(2 * tt)],
            dim=-1,
        )
        return self.position_projection(features.reshape(1, height * width, 5))

    def _transform(self, tokens):
        if self.use_checkpoint and self.training:
            for layer in self.transformer.layers:
                tokens = checkpoint(layer, tokens, use_reentrant=False)
            if self.transformer.norm is not None:
                tokens = self.transformer.norm(tokens)
            return tokens
        return self.transformer(tokens)

    def forward(self, x):
        coordinates = self._coordinate_features(x).expand(x.shape[0], -1, -1, -1)
        x0 = self.stem(torch.cat([x, coordinates], dim=1))
        x1 = self.encoder1(self.down1(x0))
        x2 = self.encoder2(self.down2(x1))

        tokens = self.patch_embed(x2)
        batch, hidden, token_height, token_width = tokens.shape
        tokens = tokens.flatten(2).transpose(1, 2)
        tokens = tokens + self._token_positions(
            token_height, token_width, tokens.device, tokens.dtype
        )
        tokens = self._transform(tokens)
        x = tokens.transpose(1, 2).reshape(batch, hidden, token_height, token_width)

        x = self.bottleneck(x)
        x = self.decoder2(x, x2)
        x = self.decoder1(x, x1)
        x = self.decoder0(x, x0)
        return self.head(x)
