"""Annulus-only objectives and pixel-weighted Cartesian evaluation."""

import math

import torch
import torch.nn.functional as F


def masked_mean(values, mask):
    count = mask.sum()
    if count <= 0:
        raise ValueError("Objective/metric mask contains no valid pixels")
    return (values * mask).sum() / count


def reconstruct(polar, batch, geometry):
    cartesian = geometry.to_cartesian(polar.float())
    return torch.where(batch["inner_mask"].bool(), batch["inner_cart"], cartesian)


def completion_loss(prediction, batch, geometry, settings):
    target, mask = batch["polar_target"], batch["polar_mask"]
    radius = geometry.radii.to(prediction)[None, None, :, None]
    huber = F.smooth_l1_loss(
        prediction.float(), target, reduction="none", beta=settings["huber_beta"]
    )
    polar = masked_mean(huber, mask * radius)
    gradient = prediction.new_zeros((), dtype=torch.float32)
    if settings["gradient_weight"] > 0:
        radial_error = (prediction[..., 1:, :] - prediction[..., :-1, :]) - (
            target[..., 1:, :] - target[..., :-1, :]
        )
        previous_valid = (mask + batch["inputs"][:, 2:3]).clamp(max=1)
        gradient = masked_mean(
            radial_error.abs(), mask[..., 1:, :] * previous_valid[..., :-1, :]
        )
        angular_error = (prediction - prediction.roll(1, -1)) - (target - target.roll(1, -1))
        gradient = gradient + masked_mean(angular_error.abs(), mask * mask.roll(1, -1))
    cartesian = reconstruct(prediction, batch, geometry)
    cartesian_loss = masked_mean((cartesian - batch["cart_target"]).square(), batch["cart_mask"])
    total = settings.get("polar_weight", 1.0) * polar + settings["cartesian_weight"] * cartesian_loss
    total = total + settings["gradient_weight"] * gradient
    return total, cartesian


def baseline_predictions(inputs):
    known, mask = inputs[:, 1:2], inputs[:, 2:3]
    rows = torch.arange(inputs.shape[-2], device=inputs.device)[None, None, :, None]
    indices = torch.where(mask.bool(), rows, -1).amax(dim=-2, keepdim=True)
    if (indices < 0).any():
        raise ValueError("Every angular ray needs at least one known sample")
    boundary = known.gather(-2, indices).expand_as(known)
    x = torch.log1p(rows.float()).expand_as(known)
    count = mask.sum(-2, keepdim=True)
    mean_x = (mask * x).sum(-2, keepdim=True) / count
    mean_y = (mask * known).sum(-2, keepdim=True) / count
    variance = (mask * (x - mean_x).square()).sum(-2, keepdim=True)
    slope = (mask * (x - mean_x) * (known - mean_y)).sum(-2, keepdim=True)
    slope = slope / variance.clamp_min(1e-6)
    # Empirical fit in target units, NOT a calibrated free-space propagation model.
    trend = mean_y + slope * (x - mean_x)
    return {
        "boundary_hold": torch.where(mask.bool(), known, boundary),
        "fitted_log_distance": torch.where(mask.bool(), known, trend),
    }


class CartesianMetrics:
    def __init__(self, geometry, inner_radius, db_scale=None):
        if db_scale is not None and (not math.isfinite(db_scale) or db_scale <= 0):
            raise ValueError("db_scale must be a positive, verified affine target scale")
        self.geometry, self.inner_radius, self.db_scale = geometry, inner_radius, db_scale
        self.totals = {}
        self.samples = 0

    def add(self, name, prediction, target, mask):
        if not torch.isfinite(prediction).all():
            raise ValueError(f"Nonfinite {name} predictions")
        radius = self.geometry.cart_radius.to(prediction)[None]
        relative = (radius - self.inner_radius) / (self.geometry.radius - self.inner_radius)
        masks = {"annulus": mask}
        for index in range(4):
            masks[f"distance_quarter_{index + 1}"] = (
                mask * (relative >= index / 4) * (relative < (index + 1) / 4)
            )
            upper = target <= 1 if index == 3 else target < (index + 1) / 4
            masks[f"gain_quarter_{index + 1}"] = mask * (target >= index / 4) * upper
        regions = self.totals.setdefault(name, {})
        signed = prediction.float() - target
        error = signed.square()
        for region, selected in masks.items():
            squared, count, bias, positive = regions.get(region, (0.0, 0, 0.0, 0))
            regions[region] = (
                squared + (error * selected).sum(dtype=torch.float64).item(),
                count + int(selected.sum().item()),
                bias + (signed * selected).sum(dtype=torch.float64).item(),
                positive + int(((signed > 0) * selected).sum().item()),
            )

    def result(self):
        result = {}
        for name, regions in self.totals.items():
            if regions["annulus"][1] == 0:
                raise ValueError("Evaluation contains no valid annulus pixels")
            result[name] = {}
            for region, (squared, count, bias, positive) in regions.items():
                rmse = math.sqrt(squared / count) if count else None
                values = {"valid_pixels": count, "rmse_normalized": rmse}
                values["mean_signed_error_normalized"] = bias / count if count else None
                values["overprediction_fraction"] = positive / count if count else None
                if self.db_scale is not None:
                    values["rmse_db"] = rmse * self.db_scale if rmse is not None else None
                    values["mean_gain_error_db"] = bias / count * self.db_scale if count else None
                result[name][region] = values
        return result
