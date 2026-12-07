"""Exact filename pairing, terrain-group splits, and masked completion inputs."""

import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from .geometry import PolarGeometry, centered_crop


def scene_group(name):
    # v3: <terrain>_<transmitter>[_flipped][_rotDDD].png.
    group = Path(name).stem.split("_", 1)[0]
    if not group:
        raise ValueError(f"Cannot identify terrain group: {name}")
    return group


def discover_pairs(terrain_dir, target_dir):
    directories = (Path(terrain_dir), Path(target_dir))
    for directory in directories:
        if not directory.is_dir():
            raise FileNotFoundError(directory)
    terrain, targets = ({p.name for p in directory.glob("*.png")} for directory in directories)
    if not terrain or terrain != targets:
        raise ValueError(
            f"Expected exact nonempty PNG pairs; missing targets={len(terrain - targets)}, "
            f"missing terrain={len(targets - terrain)}"
        )
    return sorted(terrain)


def make_manifest(names, seed=42, val_fraction=0.15, test_fraction=0.15):
    if not (0 < val_fraction < 1 and 0 < test_fraction < 1 and val_fraction + test_fraction < 1):
        raise ValueError("Invalid validation/test fractions")
    names = sorted(names)
    if len(set(names)) != len(names):
        raise ValueError("Duplicate filenames")
    groups = sorted({scene_group(name) for name in names})
    if len(groups) < 3:
        raise ValueError("At least three independent terrain groups are required")
    random.Random(seed).shuffle(groups)
    n_val = max(1, int(len(groups) * val_fraction))
    n_test = max(1, int(len(groups) * test_fraction))
    if n_val + n_test >= len(groups):
        raise ValueError("Split leaves no training groups")
    membership = {g: "validation" for g in groups[:n_val]}
    membership.update({g: "test" for g in groups[n_val:n_val + n_test]})
    result = {key: [] for key in ("train", "validation", "test")}
    for name in names:
        result[membership.get(scene_group(name), "train")].append(name)
    return {
        "seed": seed,
        "pair_sha256": hashlib.sha256("\n".join(names).encode()).hexdigest(),
        "group_rule": "filename prefix before first underscore (terrain ID)",
        "splits": result,
    }


def validate_manifest(manifest, names):
    splits = manifest["splits"]
    if set(splits) != {"train", "validation", "test"} or not all(splits.values()):
        raise ValueError("Manifest requires three nonempty splits")
    flat = [name for values in splits.values() for name in values]
    if len(flat) != len(set(flat)) or sorted(flat) != sorted(names):
        raise ValueError("Manifest must partition exactly the discovered pairs")
    signature = hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()
    if manifest["pair_sha256"] != signature:
        raise ValueError("Manifest dataset fingerprint changed")
    groups = [{scene_group(n) for n in values} for values in splits.values()]
    if any(a & b for i, a in enumerate(groups) for b in groups[i + 1:]):
        raise ValueError("Terrain-group leakage across splits")


def load_image(path, canonical_side, nearest=False):
    with Image.open(path) as image:
        if image.mode != "L":
            raise ValueError(f"Expected 8-bit grayscale data, got {image.mode}: {path}")
        if image.size != (canonical_side, canonical_side):
            method = Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR
            image = image.resize((canonical_side, canonical_side), method)
        array = np.array(image, dtype=np.float32, copy=True) / 255.0
    return torch.from_numpy(array)[None]


class CompletionDataset(Dataset):
    def __init__(self, names, data_config, inner_side, outer_side):
        self.names = list(names)
        self.config = data_config
        canonical = int(data_config["canonical_side"])
        if inner_side % 2 or not 0 < inner_side < outer_side <= canonical:
            raise ValueError("Require even nested crop sizes within the canonical image")
        self.inner_radius = inner_side // 2
        self.geometry = PolarGeometry(outer_side, int(data_config["angles"]))
        self.coordinates = self.geometry.coordinates(
            self.inner_radius, data_config["pixel_spacing"], data_config["distance_scale"]
        )
        self.mode = data_config["conditioning"]
        if self.mode not in ("oracle", "predictions"):
            raise ValueError("Conditioning must be oracle or predictions")
        if self.mode == "predictions" and not data_config.get("prediction_dir"):
            raise ValueError("Prediction conditioning requires prediction_dir; no oracle fallback")

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        config, geometry = self.config, self.geometry
        canonical = int(config["canonical_side"])
        terrain = load_image(Path(config["terrain_dir"]) / name, canonical)
        target = load_image(Path(config["target_dir"]) / name, canonical)
        center = (canonical // 2, canonical // 2)
        if config.get("transmitter_dir"):
            antenna = load_image(Path(config["transmitter_dir"]) / name, canonical, nearest=True)
            positions = torch.nonzero(antenna[0] > 0)
            if positions.shape[0] != 1:
                raise ValueError(f"Expected exactly one nonzero transmitter pixel: {name}")
            center = tuple(int(v) for v in positions[0])
        source = target
        if self.mode == "predictions":
            prediction_path = Path(config["prediction_dir"]) / name
            source_array = np.load(prediction_path.with_suffix(".npy"), allow_pickle=False)
            if source_array.shape != (canonical, canonical):
                raise ValueError(f"Prediction must be a full canonical-size array: {name}")
            if not np.issubdtype(source_array.dtype, np.floating):
                raise ValueError(f"Prediction must contain floating-point normalized targets: {name}")
            if not np.isfinite(source_array).all():
                raise ValueError(f"Nonfinite prediction: {name}")
            source = torch.tensor(source_array, dtype=torch.float32)[None]
        terrain, valid = centered_crop(terrain, geometry.side, center)
        target, _ = centered_crop(target, geometry.side, center)
        source, _ = centered_crop(source, geometry.side, center)
        inner = (geometry.cart_radius < self.inner_radius).float() * valid
        # Mask BEFORE resampling: outer target pixels must not enter the known input.
        support = geometry.to_polar(inner)
        known_mask = (
            (geometry.radii[:, None] < self.inner_radius)[None]
            & (support > 1e-6)
        ).float()
        known = geometry.to_polar(source * inner) / support.clamp_min(1e-6)
        known = known * known_mask
        cart_mask = valid * (geometry.cart_radius >= self.inner_radius)
        cart_mask *= (geometry.cart_radius < geometry.radius)
        if config["outdoor_only"]:
            cart_mask *= (terrain <= 0).float()
        polar_mask = geometry.to_polar(cart_mask, mode="nearest")
        polar_mask *= (geometry.radii[:, None] >= self.inner_radius)[None]
        polar_mask *= (geometry.radii[:, None] < geometry.radius)[None]
        if cart_mask.sum() == 0 or polar_mask.sum() == 0:
            raise ValueError(f"No valid outdoor annulus pixels: {name}")
        inputs = torch.cat((
            geometry.to_polar(terrain), known, known_mask,
            self.coordinates, geometry.to_polar(valid),
        ))
        return {
            "name": name, "inputs": inputs,
            "polar_target": geometry.to_polar(target), "polar_mask": polar_mask,
            "cart_target": target, "cart_mask": cart_mask,
            "inner_cart": source * inner, "inner_mask": inner,
        }


def read_manifest(path, names):
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_manifest(manifest, names)
    return manifest
