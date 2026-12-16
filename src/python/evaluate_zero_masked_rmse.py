"""Reaggregate masked errors with the full Cartesian pixel denominator."""

import argparse
import json
import math
from pathlib import Path


def zero_masked_metric(region, total_pixels, db_scale=87.0):
    count = int(region["valid_pixels"])
    mse = float(region["mse"])
    if not 0 < count <= total_pixels or not math.isfinite(mse) or mse < 0:
        raise ValueError("Invalid source metric or pixel count")
    adjusted_mse = mse * count / total_pixels
    return {
        "mse": adjusted_mse,
        "rmse_db": math.sqrt(adjusted_mse) * db_scale,
        "error_contributing_pixels": count,
        "denominator_pixels": total_pixels,
        "original_region_rmse_db": math.sqrt(mse) * db_scale,
    }


def evaluate(directory):
    directory = Path(directory)
    legacy = json.loads((directory / "legacy-mamba.json").read_text())
    transformer = json.loads((directory / "medium-transformer-all-pixels.json").read_text())
    if legacy["equivalent_polar_validation_split_sha256"] != transformer["validation_split_sha256"]:
        raise ValueError("Models used different validation images")
    samples = legacy["metrics"]["samples"]
    if samples != transformer["metrics"]["samples"]:
        raise ValueError("Models used different sample counts")
    total = samples * 256 * 256
    models = {}
    for name, result in (("legacy_mamba", legacy), ("medium_transformer_original_best", transformer)):
        metrics = result["metrics"]
        if metrics["all_pixels"]["valid_pixels"] != total:
            raise ValueError("Unexpected Cartesian image size")
        models[name] = {
            "checkpoint": result["checkpoint"],
            "checkpoint_sha256": result["checkpoint_sha256"],
            "buildings_zeroed": zero_masked_metric(metrics["outdoor"], total),
            "buildings_and_outside_circle_zeroed": zero_masked_metric(metrics["masked_cartesian"], total),
        }
    return {
        "status": "complete",
        "method": "Exact reaggregation of saved global MSE and pixel counts; no new model inference",
        "samples": samples,
        "image_size": [256, 256],
        "db_scale": 87.0,
        "validation_split_sha256": transformer["validation_split_sha256"],
        "mask_semantics": "Zero BOTH prediction and target at excluded pixels; divide squared-error sum by every image pixel",
        "buildings_zeroed": "Outdoor errors over the entire square remain, including outdoor pixels outside the circle",
        "buildings_and_outside_circle_zeroed": "Only shared outdoor-circle errors remain; buildings and outside-circle pixels count as zero error",
        "checkpoint_scope": "Original matched checkpoints; not the subsequent fine-tuning trials",
        "models": models,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    destination = Path(args.output)
    if destination.exists():
        raise FileExistsError(destination)
    result = evaluate(args.results_dir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))
