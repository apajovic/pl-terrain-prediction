"""Terrain-only inputs with the original canonical maps, splits, and masks."""

from pathlib import Path

import torch
from torch.utils.data import Dataset

from ..data import load_image
from ..geometry import PolarGeometry, centered_crop


class RolloutDataset(Dataset):
    def __init__(self, names, config, side):
        self.names, self.config = list(names), config
        self.geometry = PolarGeometry(side, config["angles"])
        self.inner_radius = side // 4
        coordinates = self.geometry.coordinates(self.inner_radius, config["pixel_spacing"],
                                                 config["distance_scale"])
        self.coordinates = coordinates[[0, 2, 3]]

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name, config, geometry = self.names[index], self.config, self.geometry
        canonical = config["canonical_side"]
        terrain = load_image(Path(config["terrain_dir"]) / name, canonical)
        target = load_image(Path(config["target_dir"]) / name, canonical)
        antenna = load_image(Path(config["transmitter_dir"]) / name, canonical, nearest=True)
        positions = torch.nonzero(antenna[0] > 0)
        if positions.shape[0] != 1:
            raise ValueError(f"Expected exactly one transmitter pixel: {name}")
        center = tuple(int(value) for value in positions[0])
        terrain, valid = centered_crop(terrain, geometry.side, center)
        target, _ = centered_crop(target, geometry.side, center)
        cart_mask = valid * (terrain <= 0) * (geometry.cart_radius > 0)
        cart_mask *= geometry.cart_radius < geometry.radius
        polar_mask = geometry.to_polar(cart_mask, mode="nearest")
        polar_mask *= (geometry.radii[:, None] > 0)[None]
        polar_mask *= (geometry.radii[:, None] < geometry.radius)[None]
        if cart_mask.sum() <= 0 or polar_mask.sum() <= 0:
            raise ValueError(f"No valid outdoor labels: {name}")
        inputs = torch.cat((geometry.to_polar(terrain), geometry.to_polar(valid), self.coordinates))
        # Core/halo terrain beyond the supplied crop must be explicitly unavailable.
        radial_support = (geometry.radii[:, None] < geometry.radius)[None]
        inputs[:2] *= radial_support
        return {
            "name": name, "inputs": inputs, "cart_target": target,
            "polar_target": geometry.to_polar(target), "cart_mask": cart_mask,
            "polar_mask": polar_mask, "inner_mask": torch.zeros_like(valid),
            "inner_cart": torch.zeros_like(target),
        }
