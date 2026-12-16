import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .polar_transunet import PolarConv2d, PolarResidualBlock, _group_count


class PolarAtrousConv2d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        dilation=(1, 1),
        groups=1,
        bias=False,
    ):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        if isinstance(dilation, int):
            dilation = (dilation, dilation)
        self.radial_padding = dilation[0] * (kernel_size[0] - 1) // 2
        self.angular_padding = dilation[1] * (kernel_size[1] - 1) // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=0,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )

    def forward(self, x):
        if self.angular_padding:
            x = F.pad(
                x,
                (self.angular_padding, self.angular_padding, 0, 0),
                mode="circular",
            )
        if self.radial_padding:
            x = F.pad(
                x,
                (0, 0, self.radial_padding, self.radial_padding),
                mode="replicate",
            )
        return self.conv(x)


class PolarDilatedResidualBlock(nn.Module):
    def __init__(self, channels, dilation=1, bottleneck_ratio=2):
        super().__init__()
        hidden = max(8, channels // int(bottleneck_ratio))
        self.block = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(hidden), hidden),
            nn.GELU(),
            PolarAtrousConv2d(
                hidden,
                hidden,
                kernel_size=3,
                dilation=(dilation, dilation),
                groups=hidden,
                bias=False,
            ),
            nn.GroupNorm(_group_count(hidden), hidden),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(channels), channels),
        )

    def forward(self, x):
        return F.gelu(x + self.block(x))


class PolarDownsample(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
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
        return self.block(x)


class PolarASPP(nn.Module):
    def __init__(self, channels, rate=4):
        super().__init__()
        branch_channels = max(16, channels // 4)

        def atrous_branch(dilation):
            return nn.Sequential(
                PolarAtrousConv2d(
                    channels,
                    branch_channels,
                    kernel_size=3,
                    dilation=dilation,
                    bias=False,
                ),
                nn.GroupNorm(
                    _group_count(branch_channels),
                    branch_channels,
                ),
                nn.GELU(),
            )

        self.pointwise = nn.Sequential(
            nn.Conv2d(channels, branch_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(branch_channels), branch_channels),
            nn.GELU(),
        )
        self.local = atrous_branch((1, 1))
        self.radial = atrous_branch((int(rate), 1))
        self.angular = atrous_branch((1, int(rate)))
        self.mixed = atrous_branch((int(rate), int(rate)))
        self.pool_projection = nn.Sequential(
            nn.Conv2d(channels, branch_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_group_count(branch_channels), branch_channels),
            nn.GELU(),
        )
        self.project = nn.Sequential(
            nn.Conv2d(
                branch_channels * 6,
                channels,
                kernel_size=1,
                bias=False,
            ),
            nn.GroupNorm(_group_count(channels), channels),
            nn.GELU(),
        )

    def forward(self, x):
        pooled = F.adaptive_avg_pool2d(x, output_size=1)
        pooled = self.pool_projection(pooled)
        pooled = F.interpolate(
            pooled,
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return self.project(
            torch.cat(
                [
                    self.pointwise(x),
                    self.local(x),
                    self.radial(x),
                    self.angular(x),
                    self.mixed(x),
                    pooled,
                ],
                dim=1,
            )
        )


class PolarTransformerMixer(nn.Module):
    def __init__(
        self,
        channels,
        num_layers=2,
        num_heads=4,
        mlp_ratio=2,
        dropout=0.05,
        independent_layer_init=False,
    ):
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError("Transformer channels must be divisible by num_heads")
        self.position_projection = nn.Sequential(
            nn.Linear(5, channels),
            nn.GELU(),
            nn.Linear(channels, channels),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=channels,
            nhead=int(num_heads),
            dim_feedforward=channels * int(mlp_ratio),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=int(num_layers),
            norm=nn.LayerNorm(channels),
            enable_nested_tensor=False,
        )
        if independent_layer_init:
            # TransformerEncoder otherwise clones the template's initial weights.
            for encoder_layer in self.encoder.layers:
                encoder_layer.apply(self._initialize_layer)

    @staticmethod
    def _initialize_layer(module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.MultiheadAttention):
            nn.init.xavier_uniform_(module.in_proj_weight)
            if module.in_proj_bias is not None:
                nn.init.zeros_(module.in_proj_bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def _positions(self, height, width, device, dtype):
        radius = torch.linspace(0.0, 1.0, height, device=device, dtype=dtype)
        theta = torch.arange(width, device=device, dtype=dtype)
        theta = theta * (2.0 * math.pi / width)
        rr, tt = torch.meshgrid(radius, theta, indexing="ij")
        features = torch.stack(
            [
                rr,
                torch.sin(tt),
                torch.cos(tt),
                torch.sin(2.0 * tt),
                torch.cos(2.0 * tt),
            ],
            dim=-1,
        )
        return self.position_projection(features.reshape(1, height * width, 5))

    def forward(self, x):
        batch, channels, height, width = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        tokens = tokens + self._positions(
            height,
            width,
            tokens.device,
            tokens.dtype,
        )
        tokens = self.encoder(tokens)
        return tokens.transpose(1, 2).reshape(batch, channels, height, width)


class HybridContext(nn.Module):
    def __init__(self, channels, params):
        super().__init__()
        multiscale_type = str(params.get("multiscale_context", "none")).lower()
        global_type = str(params.get("global_mixer", "none")).lower()
        self.routing = str(params.get("context_routing", "parallel")).lower()
        if self.routing not in {"parallel", "sequential", "transformer_only"}:
            raise ValueError(f"Unknown context routing: {self.routing}")
        if self.routing == "sequential" and (
            multiscale_type != "polar_aspp" or global_type != "transformer"
        ):
            raise ValueError("Sequential routing requires polar_aspp and transformer")
        if self.routing == "transformer_only" and (
            multiscale_type != "none" or global_type != "transformer"
        ):
            raise ValueError("Transformer-only routing requires no multiscale context")
        self.multiscale = None
        self.global_mixer = None

        if multiscale_type == "polar_aspp":
            self.multiscale = PolarASPP(
                channels,
                rate=int(params.get("aspp_rate", 4)),
            )
        elif multiscale_type != "none":
            raise ValueError(f"Unknown multiscale context: {multiscale_type}")

        if global_type == "transformer":
            self.global_mixer = PolarTransformerMixer(
                channels,
                num_layers=int(params.get("transformer_layers", 2)),
                num_heads=int(params.get("transformer_heads", 4)),
                mlp_ratio=int(params.get("transformer_mlp_ratio", 2)),
                dropout=float(params.get("dropout_rate", 0.05)),
                independent_layer_init=bool(
                    params.get("transformer_independent_init", False)
                ),
            )
        elif global_type == "axial_mamba":
            from .polar_mamba import AxialPolarMambaBlock

            mixer_blocks = int(params.get("mixer_blocks", 1))
            if mixer_blocks < 1:
                raise ValueError("Axial Mamba mixer_blocks must be at least 1")
            block_options = {
                "d_state": int(params.get("ssm_d_state", 16)),
                "d_conv": int(params.get("ssm_d_conv", 4)),
                "expand": int(params.get("ssm_expand", 2)),
                "angular_context": int(params.get("angular_context", 8)),
                "max_sequences_per_chunk": int(
                    params.get("max_sequences_per_chunk", 2048)
                ),
                "dropout": float(params.get("dropout_rate", 0.05)),
            }
            self.global_mixer = nn.Sequential(
                *[
                    AxialPolarMambaBlock(channels, **block_options)
                    for _ in range(mixer_blocks)
                ]
            )
        elif global_type != "none":
            raise ValueError(f"Unknown global mixer: {global_type}")

        branch_count = 1 + int(self.multiscale is not None) + int(
            self.global_mixer is not None
        )
        self.project = (
            nn.Identity()
            if branch_count == 1 or self.routing != "parallel"
            else nn.Sequential(
                nn.Conv2d(
                    channels * branch_count,
                    channels,
                    kernel_size=1,
                    bias=False,
                ),
                nn.GroupNorm(_group_count(channels), channels),
                nn.GELU(),
            )
        )

    def forward(self, x):
        if self.routing == "sequential":
            return self.global_mixer(self.multiscale(x))
        if self.routing == "transformer_only":
            return self.global_mixer(x)
        features = [x]
        if self.multiscale is not None:
            features.append(self.multiscale(x))
        if self.global_mixer is not None:
            features.append(self.global_mixer(x))
        return self.project(torch.cat(features, dim=1)) if len(features) > 1 else x


class PolarHybridDecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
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
        self.refine = PolarResidualBlock(out_channels, out_channels)

    def forward(self, x, skip):
        x = F.interpolate(
            x,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return self.refine(self.project(torch.cat([x, skip], dim=1)))


class PolarHybridUNet(nn.Module):
    def __init__(self, config):
        super().__init__()
        params = config.get("model.params", {}) or {}
        input_channels = int(params.get("input_channels", 1))
        widths = [int(value) for value in params.get("widths", [32, 64, 128, 192])]
        depths = [int(value) for value in params.get("depths", [1, 1, 2, 2])]
        dilations = [
            int(value) for value in params.get("encoder_dilations", [1, 1, 2, 4])
        ]
        encoder_type = str(params.get("encoder_type", "residual")).lower()
        if len(widths) != 4 or len(depths) != 4 or len(dilations) != 4:
            raise ValueError("Polar hybrid requires four widths, depths, and dilations")
        if encoder_type not in {"residual", "dilated"}:
            raise ValueError(f"Unknown encoder type: {encoder_type}")

        self.stem = nn.Sequential(
            PolarConv2d(
                input_channels + 3,
                widths[0],
                kernel_size=3,
                bias=False,
            ),
            nn.GroupNorm(_group_count(widths[0]), widths[0]),
            nn.GELU(),
        )
        self.encoder_stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for index, (channels, depth) in enumerate(zip(widths, depths)):
            if encoder_type == "residual":
                blocks = [
                    PolarResidualBlock(channels, channels)
                    for _ in range(depth)
                ]
            else:
                blocks = [
                    PolarDilatedResidualBlock(
                        channels,
                        dilation=dilations[index],
                    )
                    for _ in range(depth)
                ]
            self.encoder_stages.append(nn.Sequential(*blocks))
            if index < len(widths) - 1:
                self.downsamples.append(
                    PolarDownsample(channels, widths[index + 1])
                )

        self.context = HybridContext(widths[-1], params)
        reversed_widths = list(reversed(widths))
        self.decoder = nn.ModuleList(
            [
                PolarHybridDecoderBlock(
                    reversed_widths[index],
                    reversed_widths[index + 1],
                    reversed_widths[index + 1],
                )
                for index in range(3)
            ]
        )
        self.head = nn.Conv2d(widths[0], 1, kernel_size=1)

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

    def forward(self, x):
        coordinates = self._coordinate_features(x).expand(x.shape[0], -1, -1, -1)
        x = self.stem(torch.cat([x, coordinates], dim=1))
        skips = []
        for index, stage in enumerate(self.encoder_stages):
            x = stage(x)
            skips.append(x)
            if index < len(self.downsamples):
                x = self.downsamples[index](x)

        x = self.context(x)
        skips.pop()
        for block in self.decoder:
            x = block(x, skips.pop())
        return self.head(x)
