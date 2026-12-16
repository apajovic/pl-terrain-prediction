import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DifferentiableCartesianToPolar(nn.Module):
    def __init__(self, output_size=(256, 256)):
        super().__init__()
        self.output_size = tuple(output_size)
        self.register_buffer("_grid", torch.empty(0), persistent=False)
        self._cartesian_size = None

    def _build_grid(self, height, width, device, dtype):
        radial_samples, angular_samples = self.output_size
        center_y = height / 2.0
        center_x = width / 2.0
        max_radius = min(
            center_y,
            center_x,
            height - center_y,
            width - center_x,
        )
        radius = torch.linspace(
            0.0,
            max_radius,
            radial_samples,
            device=device,
            dtype=dtype,
        )
        angle = (
            torch.arange(angular_samples, device=device, dtype=dtype)
            * (2.0 * math.pi / angular_samples)
        )
        rr, theta = torch.meshgrid(radius, angle, indexing="ij")
        x = center_x + rr * torch.cos(theta)
        y = center_y + rr * torch.sin(theta)
        grid_x = 2.0 * x / max(1, width - 1) - 1.0
        grid_y = 2.0 * y / max(1, height - 1) - 1.0
        self._grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
        self._cartesian_size = (height, width)

    def forward(self, cartesian):
        height, width = cartesian.shape[-2:]
        if (
            self._cartesian_size != (height, width)
            or self._grid.device != cartesian.device
            or self._grid.dtype != cartesian.dtype
        ):
            self._build_grid(height, width, cartesian.device, cartesian.dtype)
        grid = self._grid.expand(cartesian.shape[0], -1, -1, -1)
        return F.grid_sample(
            cartesian,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )


class DifferentiablePolarToCartesian(nn.Module):
    def __init__(self, output_size=(256, 256)):
        super().__init__()
        self.output_size = tuple(output_size)
        self.register_buffer("_grid", torch.empty(0), persistent=False)
        self.register_buffer("_circle_mask", torch.empty(0), persistent=False)
        self._polar_size = None

    def _build_grid(self, polar_height, polar_width, device, dtype):
        output_height, output_width = self.output_size
        center_y = output_height / 2.0
        center_x = output_width / 2.0
        max_radius = min(
            center_y,
            center_x,
            output_height - center_y,
            output_width - center_x,
        )

        yy, xx = torch.meshgrid(
            torch.arange(output_height, device=device, dtype=dtype),
            torch.arange(output_width, device=device, dtype=dtype),
            indexing="ij",
        )
        dx = xx - center_x
        dy = yy - center_y
        radius = torch.sqrt(dx.square() + dy.square())
        angle = torch.remainder(torch.atan2(dy, dx), 2.0 * math.pi)

        angular_index = angle * polar_width / (2.0 * math.pi)
        radial_index = radius * (polar_height - 1) / max_radius
        grid_x = 2.0 * angular_index / polar_width - 1.0
        grid_y = 2.0 * radial_index / (polar_height - 1) - 1.0

        circle_mask = radius <= max_radius
        grid_x = torch.where(circle_mask, grid_x, torch.full_like(grid_x, 2.0))
        grid_y = torch.where(circle_mask, grid_y, torch.full_like(grid_y, 2.0))
        self._grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
        self._circle_mask = circle_mask.unsqueeze(0).unsqueeze(0)
        self._polar_size = (polar_height, polar_width)

    def forward(self, polar):
        polar_height, polar_width = polar.shape[-2:]
        if (
            self._polar_size != (polar_height, polar_width)
            or self._grid.device != polar.device
            or self._grid.dtype != polar.dtype
        ):
            self._build_grid(
                polar_height,
                polar_width,
                polar.device,
                polar.dtype,
            )

        periodic_polar = torch.cat([polar, polar[..., :1]], dim=-1)
        grid = self._grid.expand(polar.shape[0], -1, -1, -1)
        return F.grid_sample(
            periodic_polar,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )

    @property
    def circle_mask(self):
        return self._circle_mask
