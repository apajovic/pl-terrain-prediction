"""Unchanged labels with fixed/range-varied support and explicitly known centers."""

import json
import hashlib
import io
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..pathloss_rollout.data import RolloutDataset
from ..data import load_image


def verify_prediction_provenance(path, manifest, known_side, canonical_side):
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {"status": "complete", "pair_sha256": manifest["pair_sha256"],
                "known_side": known_side, "canonical_side": canonical_side,
                "target_encoding": "PNG/255", "source_context_side": known_side}
    for key, value in required.items():
        if report.get(key) != value:
            raise ValueError(f"Upstream prediction provenance mismatch: {key}")
    trained = set(report["trained_terrain_groups"])
    allowed = {name.split("_", 1)[0] for name in manifest["splits"]["train"]}
    if not trained or not trained <= allowed:
        raise ValueError("Upstream training groups are not restricted to the experiment training split")
    expected = {name for split in manifest["splits"].values() for name in split}
    if set(report["prediction_sha256"]) != expected:
        raise ValueError("Prediction cache does not cover the exact paired dataset")
    return report


class LocalDataset(Dataset):
    def __init__(self, names, data, side, known_side=0, prediction_dir=None, training=False, epoch=0):
        self.source = RolloutDataset(names, data, side)
        self.names, self.geometry = self.source.names, self.source.geometry
        self.inner_radius = known_side // 2 if known_side else side // 4
        self.known_side, self.prediction_dir = known_side, prediction_dir
        self.training, self.epoch = training, epoch
        self.prediction_hashes = None
        if prediction_dir:
            provenance = json.loads((Path(prediction_dir) / "provenance.json").read_text(encoding="utf-8"))
            self.prediction_hashes = provenance["prediction_sha256"]

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        sample = self.source[index]
        geometry = self.geometry
        if not self.known_side:
            return sample
        canonical = self.source.config["canonical_side"]
        antenna = load_image(Path(self.source.config["transmitter_dir"]) / sample["name"], canonical, nearest=True)
        cy, cx = torch.nonzero(antenna[0] > 0)[0].tolist()
        yy, xx = torch.meshgrid(torch.arange(geometry.side), torch.arange(geometry.side), indexing="ij")
        sy, sx = yy + cy - geometry.radius, xx + cx - geometry.radius
        valid = ((sy >= 0) & (sy < canonical) & (sx >= 0) & (sx < canonical))[None]
        inner = (geometry.cart_radius < self.known_side // 2) & valid
        if self.prediction_dir is None:
            observed = sample["cart_target"]
        else:
            path = Path(self.prediction_dir) / Path(sample["name"]).with_suffix(".npy")
            contents = path.read_bytes()
            if hashlib.sha256(contents).hexdigest() != self.prediction_hashes[sample["name"]]:
                raise ValueError(f"Upstream prediction hash mismatch: {path}")
            values = np.load(io.BytesIO(contents), allow_pickle=False)
            if values.shape != (self.known_side, self.known_side) or values.dtype != np.float32 or not np.isfinite(values).all():
                raise ValueError(f"Invalid centered upstream prediction: {path}")
            observed = torch.zeros_like(sample["cart_target"])
            margin = (geometry.side - self.known_side) // 2
            observed[:, margin:margin + self.known_side, margin:margin + self.known_side] = torch.from_numpy(values)
        support = geometry.to_polar(inner.float())
        known_mask = ((geometry.radii[:, None] < self.known_side // 2)[None] & (support > 1e-6)).float()
        known = geometry.to_polar(observed * inner) / support.clamp_min(1e-6)
        sample["inputs"] = torch.cat((sample["inputs"], known * known_mask, known_mask))
        sample["inner_mask"], sample["inner_cart"] = inner.float(), observed * inner
        sample["cart_mask"] *= ~inner
        sample["polar_mask"] *= (geometry.radii[:, None] >= self.known_side // 2)[None]
        return sample
