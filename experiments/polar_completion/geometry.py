"""Fixed-spacing, transmitter-centered polar grids for nested crop experiments."""

import math

import torch
import torch.nn.functional as F


class PolarGeometry:
    def __init__(self, side, angles):
        if side < 8 or side % 2 or angles < 8:
            raise ValueError("Use an even Cartesian side >= 8 and >= 8 angles")
        self.side = side
        self.radius = side // 2
        self.angles = angles
        self.radii = torch.arange(self.radius + 1, dtype=torch.float32)
        self.theta = torch.arange(angles) * (2 * math.pi / angles)
        rr, tt = torch.meshgrid(self.radii, self.theta, indexing="ij")
        x = self.radius + rr * torch.cos(tt)
        y = self.radius + rr * torch.sin(tt)
        self.polar_grid = torch.stack(
            (2 * x / (side - 1) - 1, 2 * y / (side - 1) - 1), dim=-1
        )[None]
        yy, xx = torch.meshgrid(
            torch.arange(side), torch.arange(side), indexing="ij"
        )
        dx, dy = xx - self.radius, yy - self.radius
        self.cart_radius = torch.sqrt(dx.float().square() + dy.float().square())[None]
        angle = torch.remainder(torch.atan2(dy.float(), dx.float()), 2 * math.pi)
        self.cart_grid = torch.stack(
            (angle / math.pi - 1, 2 * self.cart_radius[0] / self.radius - 1), dim=-1
        )[None]

    def to_polar(self, image, mode="bilinear"):
        if image.shape[-2:] != (self.side, self.side):
            raise ValueError("Cartesian input does not match this geometry")
        return F.grid_sample(
            image[None], self.polar_grid.to(image), mode=mode,
            padding_mode="zeros", align_corners=True,
        )[0]

    def to_cartesian(self, polar):
        if polar.shape[-2:] != (self.radius + 1, self.angles):
            raise ValueError("Polar input does not match this geometry")
        periodic = torch.cat((polar, polar[..., :1]), dim=-1)
        return F.grid_sample(
            periodic, self.cart_grid.to(polar).expand(polar.shape[0], -1, -1, -1),
            padding_mode="zeros", align_corners=True,
        )

    def coordinates(self, inner_radius, pixel_spacing, distance_scale):
        if not 0 < inner_radius < self.radius:
            raise ValueError("Known radius must be inside the requested radius")
        if pixel_spacing <= 0 or distance_scale <= 0:
            raise ValueError("Pixel spacing and fixed distance scale must be positive")
        radius = self.radii[:, None].expand(-1, self.angles)
        theta = self.theta[None].expand_as(radius)
        return torch.stack((
            radius * pixel_spacing / distance_scale,
            (radius - inner_radius) * pixel_spacing / distance_scale,
            torch.sin(theta), torch.cos(theta),
        ))


def centered_crop(image, side, center):
    """Integer crop/padding only; the validity channel marks unavailable pixels."""
    cy, cx = center
    if side % 2 or side < 8 or not (0 <= cy < image.shape[-2] and 0 <= cx < image.shape[-1]):
        raise ValueError("Invalid crop side or transmitter center")
    top, left = cy - side // 2, cx - side // 2
    height, width = image.shape[-2:]
    y0, x0 = max(0, top), max(0, left)
    y1, x1 = min(height, top + side), min(width, left + side)
    padding = (max(0, -left), max(0, left + side - width),
               max(0, -top), max(0, top + side - height))
    cropped = F.pad(image[..., y0:y1, x0:x1], padding)
    valid = F.pad(torch.ones(1, y1 - y0, x1 - x0), padding)
    return cropped, valid
