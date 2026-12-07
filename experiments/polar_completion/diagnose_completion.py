"""Validation-only, frozen-weight diagnostics for spatial extrapolation errors."""

import copy
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.python.metrics import rmse_to_dB

from . import cli
from .data import CompletionDataset, discover_pairs, validate_manifest
from .model import PolarCompletionNet
from .objective import reconstruct


class ErrorStatistics:
    def __init__(self):
        self.sums = torch.zeros(8, dtype=torch.float64)

    def add(self, prediction, target, mask):
        selected = mask.bool()
        if not selected.any():
            return
        predicted = prediction[selected].double() * rmse_to_dB(1)
        truth = target[selected].double() * rmse_to_dB(1)
        if not torch.isfinite(predicted).all() or not torch.isfinite(truth).all():
            raise ValueError("Nonfinite values in frozen-model diagnostic")
        error = predicted - truth
        self.sums += torch.stack((
            error.new_tensor(error.numel()), error.sum(), error.square().sum(),
            (error > 0).double().sum(), truth.sum(), truth.square().sum(),
            predicted.sum(), predicted.square().sum(),
        )).cpu()

    def result(self):
        count, signed, squared, positive, target_sum, target_sq, pred_sum, pred_sq = self.sums.tolist()
        if count == 0:
            return {"valid_pixels": 0}
        mean = signed / count
        return {
            "valid_pixels": int(count), "rmse_db": math.sqrt(squared / count),
            "mean_gain_error_db": mean,
            "bias_removed_rmse_db_diagnostic_only": math.sqrt(max(0, squared / count - mean ** 2)),
            "overprediction_fraction": positive / count,
            "target_std_db": math.sqrt(max(0, target_sq / count - (target_sum / count) ** 2)),
            "prediction_std_db": math.sqrt(max(0, pred_sq / count - (pred_sum / count) ** 2)),
        }


class StageStatistics:
    def __init__(self, source):
        self.source = source
        self.regions = {}

    def add(self, name, prediction, batch):
        mask, target = batch["cart_mask"], batch["cart_target"]
        radius = self.source.geometry.cart_radius.to(prediction)[None]
        inner, outer = self.source.inner_radius, self.source.geometry.radius
        masks = {"annulus": mask, "first_four_pixels": mask * (radius < inner + 4)}
        for index in range(4):
            relative = (radius - inner) / (outer - inner)
            masks[f"distance_quarter_{index + 1}"] = mask * (relative >= index / 4) * (relative < (index + 1) / 4)
            upper = target <= 1 if index == 3 else target < (index + 1) / 4
            masks[f"target_gain_quarter_{index + 1}"] = mask * (target >= index / 4) * upper
        regions = self.regions.setdefault(name, {})
        for region, selected in masks.items():
            regions.setdefault(region, ErrorStatistics()).add(prediction, target, selected)

    def result(self):
        return {name: {region: values.result() for region, values in regions.items()}
                for name, regions in self.regions.items()}


@torch.inference_mode()
def evaluate_stage(model, source, config, device, transfer=False, probes=True):
    loader = DataLoader(
        source, batch_size=config["training"]["batch_size"],
        num_workers=config["training"]["num_workers"], pin_memory=True,
    )
    statistics = StageStatistics(source)
    response = ErrorStatistics()
    scale = source.geometry.side / config["task"]["train_outer_side"]
    range_correction_db = -20 * math.log10(scale)
    samples = 0
    for batch in loader:
        batch = cli.to_device(batch, device)
        inputs = batch["inputs"]
        prediction = reconstruct(model(inputs), batch, source.geometry)
        statistics.add("native", prediction, batch)
        reference = reconstruct(batch["polar_target"], batch, source.geometry)
        statistics.add("target_polar_roundtrip_reference", reference, batch)
        if probes:
            shifted = inputs.clone()
            shifted[:, 1:2] += 0.05 * shifted[:, 2:3] * (shifted[:, :1] <= 0)
            shifted_prediction = reconstruct(model(shifted), batch, source.geometry)
            # Target zero makes the statistics describe output changes, not accuracy.
            response.add(shifted_prediction - prediction, torch.zeros_like(prediction), batch["cart_mask"])
            if transfer:
                corrected = prediction + range_correction_db / rmse_to_dB(1)
                statistics.add("fixed_range_correction_no_fit", corrected, batch)
                relative = inputs.clone()
                relative[:, 3:5] /= scale
                statistics.add("coordinate_range_rescaled_only", reconstruct(model(relative), batch, source.geometry), batch)
        samples += inputs.shape[0]
    result = {"samples": samples, "angles": source.geometry.angles, "methods": statistics.result()}
    if probes:
        change = response.result()
        result["inner_gain_sensitivity"] = {
            "input_shift_db": 0.05 * rmse_to_dB(1),
            "mean_outer_output_change_db": change["mean_gain_error_db"],
            "mean_response_ratio": change["mean_gain_error_db"] / (0.05 * rmse_to_dB(1)),
            "interpretation": "Input sensitivity only, not a physical counterfactual or trained ablation",
        }
    if transfer and probes:
        result["range_correction_db"] = range_correction_db
    return result


def main():
    run = cli.EXPERIMENT / "artifacts" / "oracle-radial-gru-seed42"
    checkpoint_path = run / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config, manifest = checkpoint["config"], checkpoint["manifest"]
    validate_manifest(manifest, discover_pairs(config["data"]["terrain_dir"], config["data"]["target_dir"]))
    if not torch.cuda.is_available():
        raise RuntimeError("Run these full-validation diagnostics in the existing CUDA environment")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    model = PolarCompletionNet(**config["model"]).to(device).eval().requires_grad_(False)
    model.load_state_dict(checkpoint["model"], strict=True)
    output = run / "improvement_diagnostics"
    output.mkdir(exist_ok=True)
    result = {
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "diagnostic_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "split": "validation_only", "weight_updates": 0,
        "status": "running",
        "runtime": {"torch": torch.__version__, "cuda": torch.version.cuda,
                    "device": torch.cuda.get_device_name(device)},
        "positive_error_means": "Predicted gain is too strong",
        "stages": {},
    }
    for name, transfer, angles in (("same_scale", False, 256), ("transfer", True, 256), ("transfer_angles512", True, 512)):
        data_config = copy.deepcopy(config["data"])
        data_config["angles"] = angles
        prefix = "transfer" if transfer else "train"
        source = CompletionDataset(
            manifest["splits"]["validation"], data_config,
            config["task"][f"{prefix}_inner_side"], config["task"][f"{prefix}_outer_side"],
        )
        result["stages"][name] = evaluate_stage(model, source, config, device, transfer, probes=angles == 256)
        cli.write_json(output / "validation.json", result)
        print(json.dumps({
            "stage": name, "samples": len(source),
            "annulus": {key: values["annulus"] for key, values in result["stages"][name]["methods"].items()},
            "inner_gain_sensitivity": result["stages"][name].get("inner_gain_sensitivity"),
        }), flush=True)
    if hashlib.sha256(checkpoint_path.read_bytes()).hexdigest() != result["checkpoint_sha256"]:
        raise RuntimeError("The frozen checkpoint changed during diagnosis")
    result["status"] = "complete"
    cli.write_json(output / "validation.json", result)
    print(json.dumps({"saved": str(output / "validation.json"), "status": "complete_no_training"}))


if __name__ == "__main__":
    main()
