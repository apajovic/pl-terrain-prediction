#!/usr/bin/env python3
"""Benchmark the dataset-level polar-to-Cartesian transformation floor."""

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))

from config import get_config
from polar_geometry import (
    DifferentiableCartesianToPolar,
    DifferentiablePolarToCartesian,
)


SCHEMA_VERSION = 1


def parse_resolution(value):
    if isinstance(value, dict):
        radial = value.get("radial", value.get("height"))
        angular = value.get("angular", value.get("width"))
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        radial, angular = value
    else:
        raise ValueError(
            f"Resolution must be [radial, angular] or an object, got {value!r}"
        )
    radial, angular = int(radial), int(angular)
    if radial < 2 or angular < 2:
        raise ValueError(f"Resolution values must be at least 2, got {value!r}")
    return radial, angular


def deterministic_validation_indices(
    dataset_size, seed, val_split, data_max_samples=None
):
    """Reproduce get_dataloaders' optional subset and random_split conventions."""
    if dataset_size < 2:
        raise ValueError("Dataset must contain at least two samples")

    base_indices = list(range(dataset_size))
    if data_max_samples is not None and int(data_max_samples) < dataset_size:
        generator = torch.Generator().manual_seed(int(seed))
        base_indices = torch.randperm(
            dataset_size, generator=generator
        )[: int(data_max_samples)].tolist()

    val_size = max(1, int(len(base_indices) * float(val_split)))
    train_size = len(base_indices) - val_size
    if train_size < 1:
        raise ValueError("Dataset must contain at least one training sample")

    generator = torch.Generator().manual_seed(int(seed))
    split_order = torch.randperm(len(base_indices), generator=generator).tolist()
    return [base_indices[index] for index in split_order[train_size:]]


def _load_grayscale(path):
    with Image.open(path) as image:
        array = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    return torch.from_numpy(array).unsqueeze(0)


def _resize(batch, size):
    if tuple(batch.shape[-2:]) == tuple(size):
        return batch
    return F.interpolate(
        batch,
        size=tuple(size),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )


def _percentile(values, percentile):
    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile))


def summarize_errors(squared_error_sum, valid_pixel_count, per_image_mse):
    global_mse = squared_error_sum / max(valid_pixel_count, 1)
    return {
        "global_masked_mse": float(global_mse),
        "global_masked_rmse": float(math.sqrt(global_mse)),
        "per_image_mse_mean": float(np.mean(per_image_mse)),
        "per_image_mse_median": float(np.median(per_image_mse)),
        "per_image_mse_p95": _percentile(per_image_mse, 95),
        "valid_pixel_count": int(valid_pixel_count),
    }


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _atomic_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def _write_csv(path, results):
    fields = [
        "resolution",
        "radial",
        "angular",
        "sample_count",
        "global_masked_mse",
        "global_masked_rmse",
        "per_image_mse_mean",
        "per_image_mse_median",
        "per_image_mse_p95",
        "valid_pixel_count",
        "elapsed_seconds",
        "wall_seconds",
        "images_per_second",
        "error_reduction_vs_256x256",
        "error_reduction_vs_256x256_percent",
        "status",
    ]
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            writer.writerow({field: result.get(field) for field in fields})
    os.replace(temporary, path)


def _sample_hash(sample_names):
    digest = hashlib.sha256()
    for name in sample_names:
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _signature(metadata):
    encoded = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


class FileSampleSource:
    def __init__(self, config, max_samples=None):
        benchmark = config.get("transform_floor_benchmark", {}) or {}
        self.mode = str(
            benchmark.get("source_mode", "stored_polar")
        ).lower()
        if self.mode not in {"stored_polar", "cartesian"}:
            raise ValueError(
                "transform_floor_benchmark.source_mode must be "
                "'stored_polar' or 'cartesian'"
            )
        self.mapping_strategy = (
            "Validation membership follows sorted input filenames; Cartesian "
            "target/mask names remove '_unwrap'. "
            + (
                "Stored polar targets are paired positionally, matching "
                "ImageToImageDataset."
                if self.mode == "stored_polar"
                else "Polar targets are generated from canonical Cartesian "
                "targets at each candidate resolution."
            )
        )
        input_dir = config.get("data.input_dir")
        if input_dir is None:
            input_dirs = config.get("data.input_dirs")
            input_dir = input_dirs[-1] if input_dirs else None
        self.input_dir = Path(input_dir) if input_dir else None
        self.polar_dir = Path(config.get("data.target_dir"))
        self.cartesian_dir = Path(config.get("data.cartesian_target_dir"))
        self.mask_dir = Path(config.get("data.cartesian_mask_dir"))
        expected_source_size = benchmark.get("source_polar_size")
        self.source_polar_size = (
            parse_resolution(expected_source_size)
            if expected_source_size is not None
            else None
        )

        required_directories = [
            self.input_dir,
            self.cartesian_dir,
            self.mask_dir,
        ]
        if self.mode == "stored_polar":
            required_directories.append(self.polar_dir)
        for directory in required_directories:
            if directory is None or not directory.is_dir():
                raise FileNotFoundError(f"Required dataset directory not found: {directory}")

        input_names = sorted(path.name for path in self.input_dir.glob("*.png"))
        polar_names = (
            sorted(path.name for path in self.polar_dir.glob("*.png"))
            if self.mode == "stored_polar"
            else input_names
        )
        if self.mode == "stored_polar" and len(input_names) != len(polar_names):
            raise ValueError(
                f"Input/polar target count mismatch: {len(input_names)} vs "
                f"{len(polar_names)}"
            )
        if (
            self.mode == "stored_polar"
            and polar_names
            and self.source_polar_size is not None
        ):
            with Image.open(self.polar_dir / polar_names[0]) as image:
                actual_size = (image.height, image.width)
            if actual_size != self.source_polar_size:
                raise ValueError(
                    f"Expected stored polar targets at radial x angular size "
                    f"{self.source_polar_size}, but {polar_names[0]} is "
                    f"{actual_size}. Refusing to benchmark an upscaled source."
                )

        seed = int(config.get("training.seed", 42))
        val_split = float(config.get("training.val_split", 0.1))
        indices = deterministic_validation_indices(
            len(input_names),
            seed,
            val_split,
            config.get("data.max_samples"),
        )
        if max_samples is not None:
            indices = indices[: int(max_samples)]
        if not indices:
            raise ValueError("No validation samples selected")

        self.samples = []
        for index in indices:
            input_name = input_names[index]
            cartesian_name = input_name.replace("_unwrap.png", ".png")
            paths = {
                "name": input_name,
                "cartesian": self.cartesian_dir / cartesian_name,
                "mask": self.mask_dir / cartesian_name,
            }
            if self.mode == "stored_polar":
                paths["polar"] = self.polar_dir / polar_names[index]
            missing = [str(path) for key, path in paths.items() if key != "name" and not path.is_file()]
            if missing:
                raise FileNotFoundError(
                    f"Missing files for validation sample {input_name}: {missing}"
                )
            self.samples.append(paths)

        self.split = {
            "seed": seed,
            "val_split": val_split,
            "data_max_samples": config.get("data.max_samples"),
            "benchmark_max_samples": max_samples,
            "full_dataset_size": len(input_names),
            "selected_validation_samples": len(self.samples),
            "source_polar_size": (
                list(self.source_polar_size)
                if self.mode == "stored_polar"
                and self.source_polar_size is not None
                else None
            ),
            "source_mode": self.mode,
        }

    def __len__(self):
        return len(self.samples)

    @property
    def sample_names(self):
        return [sample["name"] for sample in self.samples]

    @property
    def source_metadata(self):
        return {
            "input_dir": str(self.input_dir.resolve()),
            "cartesian_target_dir": str(self.cartesian_dir.resolve()),
            "building_mask_dir": str(self.mask_dir.resolve()),
            "polar_target_dir": (
                str(self.polar_dir.resolve())
                if self.mode == "stored_polar"
                else None
            ),
        }

    def batches(self, batch_size, output_size):
        for start in range(0, len(self.samples), batch_size):
            batch = self.samples[start : start + batch_size]
            cartesian = torch.stack(
                [
                    _resize(
                        _load_grayscale(item["cartesian"]).unsqueeze(0),
                        output_size,
                    ).squeeze(0)
                    for item in batch
                ]
            )
            building = torch.stack(
                [
                    _resize(
                        _load_grayscale(item["mask"]).unsqueeze(0),
                        output_size,
                    ).squeeze(0)
                    for item in batch
                ]
            )
            if self.mode == "cartesian":
                source = cartesian
            else:
                source = torch.stack(
                    [_load_grayscale(item["polar"]) for item in batch]
                )
                if (
                    self.source_polar_size is not None
                    and tuple(source.shape[-2:]) != self.source_polar_size
                ):
                    raise ValueError(
                        f"Stored polar batch has size {tuple(source.shape[-2:])}, "
                        f"expected {self.source_polar_size}"
                    )
            yield (
                source,
                cartesian,
                (building <= 0).to(torch.float32),
            )


class SyntheticSampleSource:
    mapping_strategy = "Synthetic deterministic polar gradients and building masks."
    mode = "stored_polar"

    def __init__(self, sample_count, seed):
        self.count = int(sample_count)
        self.seed = int(seed)
        self.split = {
            "seed": self.seed,
            "val_split": None,
            "data_max_samples": None,
            "benchmark_max_samples": self.count,
            "full_dataset_size": self.count,
            "selected_validation_samples": self.count,
        }

    def __len__(self):
        return self.count

    @property
    def sample_names(self):
        return [f"synthetic-{index:04d}" for index in range(self.count)]

    @property
    def source_metadata(self):
        return {"synthetic_seed": self.seed}

    def batches(self, batch_size, output_size):
        generator = torch.Generator().manual_seed(self.seed)
        wrapper = DifferentiablePolarToCartesian(output_size)
        for start in range(0, self.count, batch_size):
            count = min(batch_size, self.count - start)
            polar = torch.rand(count, 1, 48, 80, generator=generator)
            cartesian = wrapper(polar)
            building = torch.zeros_like(cartesian)
            building[..., ::11, ::13] = 1.0
            yield polar, cartesian, (building <= 0).to(torch.float32)


def benchmark_resolution(source, resolution, output_size, batch_size, device):
    radial, angular = resolution
    unwrapper = (
        DifferentiableCartesianToPolar((radial, angular)).to(device)
        if source.mode == "cartesian"
        else None
    )
    wrapper = DifferentiablePolarToCartesian(output_size).to(device)
    squared_error_sum = 0.0
    valid_pixel_count = 0
    per_image_mse = []
    elapsed_seconds = 0.0
    wall_start = time.perf_counter()

    with torch.inference_mode():
        for source_tensor, cartesian, building_valid_mask in source.batches(
            batch_size, output_size
        ):
            source_tensor = source_tensor.to(device, non_blocking=True)
            cartesian = cartesian.to(device, non_blocking=True)
            building_valid_mask = building_valid_mask.to(device, non_blocking=True)

            _synchronize(device)
            transform_start = time.perf_counter()
            polar = (
                unwrapper(source_tensor)
                if unwrapper is not None
                else _resize(source_tensor, (radial, angular))
            )
            wrapped = wrapper(polar)
            _synchronize(device)
            elapsed_seconds += time.perf_counter() - transform_start

            valid_mask = building_valid_mask * wrapper.circle_mask.to(
                device=device, dtype=wrapped.dtype
            )
            squared_error = (wrapped - cartesian).square() * valid_mask
            image_sums = squared_error.flatten(1).sum(dim=1, dtype=torch.float64)
            image_counts = valid_mask.flatten(1).sum(dim=1, dtype=torch.float64)
            if torch.any(image_counts <= 0):
                raise ValueError("A sample has no valid circular, non-building pixels")
            squared_error_sum += image_sums.sum().item()
            valid_pixel_count += int(image_counts.sum().item())
            per_image_mse.extend(
                (image_sums / image_counts.clamp_min(1.0)).cpu().tolist()
            )

    result = summarize_errors(
        squared_error_sum, valid_pixel_count, per_image_mse
    )
    result.update(
        {
            "resolution": f"{radial}x{angular}",
            "radial": radial,
            "angular": angular,
            "sample_count": len(source),
            "elapsed_seconds": elapsed_seconds,
            "wall_seconds": time.perf_counter() - wall_start,
            "images_per_second": len(source) / max(elapsed_seconds, 1e-12),
            "error_reduction_vs_256x256": None,
            "error_reduction_vs_256x256_percent": None,
            "status": "complete",
        }
    )
    return result


def _update_baseline_reductions(results):
    baseline = next(
        (item for item in results if item.get("resolution") == "256x256"), None
    )
    if baseline is None or baseline.get("status") != "complete":
        return
    baseline_mse = baseline["global_masked_mse"]
    for item in results:
        if item.get("status") == "complete":
            item["error_reduction_vs_256x256"] = (
                (baseline_mse - item["global_masked_mse"]) / baseline_mse
                if baseline_mse > 0
                else 0.0
            )
            item["error_reduction_vs_256x256_percent"] = (
                100.0 * item["error_reduction_vs_256x256"]
            )


def run(config_path, max_samples=None, smoke=False, synthetic=False, output_dir=None):
    config = get_config(config_path)
    benchmark = config.get("transform_floor_benchmark", {}) or {}
    resolutions = [
        parse_resolution(value)
        for value in benchmark.get("candidate_resolutions", [])
    ]
    if not resolutions:
        raise ValueError("transform_floor_benchmark.candidate_resolutions is empty")

    output_size = parse_resolution(benchmark.get("output_size", [256, 256]))
    batch_size = int(benchmark.get("batch_size", 8))
    if smoke:
        max_samples = int(benchmark.get("smoke_max_samples", 2))
    if max_samples is not None and int(max_samples) < 1:
        raise ValueError("max_samples must be positive")

    requested_device = str(
        benchmark.get("device", config.get("training.device", "cuda"))
    )
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA unavailable; falling back to CPU.")
        requested_device = "cpu"
    device = torch.device(requested_device)

    if synthetic:
        source = SyntheticSampleSource(max_samples or 4, config.get("training.seed", 42))
    else:
        source = FileSampleSource(config, max_samples=max_samples)

    output_root = Path(
        output_dir or benchmark.get("output_dir", "./output/transform-floor")
    )
    output_root.mkdir(parents=True, exist_ok=True)
    json_path = output_root / benchmark.get("json_filename", "results.json")
    csv_path = output_root / benchmark.get("csv_filename", "results.csv")

    signature_metadata = {
        "schema_version": SCHEMA_VERSION,
        "mode": "synthetic" if synthetic else "dataset",
        "config_path": str(Path(config_path).resolve()),
        "output_size": list(output_size),
        "sample_count": len(source),
        "sample_hash": _sample_hash(source.sample_names),
        "split": source.split,
        "source": source.source_metadata,
        "mapping_strategy": source.mapping_strategy,
        "batch_size": batch_size,
        "device": str(device),
        "timed_operation": (
            "differentiable_cartesian_unwrap_and_wrap"
            if source.mode == "cartesian"
            else "bilinear_antialiased_resize_and_differentiable_wrap"
        ),
    }
    run_signature = _signature(signature_metadata)

    if json_path.exists():
        with json_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if payload.get("run_signature") != run_signature:
            raise RuntimeError(
                f"Existing results at {json_path} belong to a different dataset, "
                "split, or benchmark configuration. Choose a new output directory."
            )
    else:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "run_signature": run_signature,
            "metadata": signature_metadata,
            "results": [],
        }

    completed = {
        item["resolution"]
        for item in payload["results"]
        if item.get("status") == "complete"
    }
    for resolution in resolutions:
        key = f"{resolution[0]}x{resolution[1]}"
        if key in completed:
            print(f"Skipping completed resolution {key}.")
            continue
        print(f"Benchmarking {key} on {len(source)} samples using {device}...")
        result = benchmark_resolution(
            source, resolution, output_size, batch_size, device
        )
        payload["results"].append(result)
        completed.add(key)
        _update_baseline_reductions(payload["results"])
        _atomic_json(json_path, payload)
        _write_csv(csv_path, payload["results"])
        print(
            f"  MSE={result['global_masked_mse']:.10f}, "
            f"RMSE={result['global_masked_rmse']:.10f}, "
            f"throughput={result['images_per_second']:.2f} images/s"
        )

    _update_baseline_reductions(payload["results"])
    _atomic_json(json_path, payload)
    _write_csv(csv_path, payload["results"])
    print(f"Results: {json_path}")
    print(f"CSV: {csv_path}")
    return payload


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark the dataset-level polar transformation floor."
    )
    parser.add_argument("--config", required=True, help="Path to benchmark config JSON.")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Limit the already-selected validation split without changing its membership.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use transform_floor_benchmark.smoke_max_samples.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use deterministic generated tensors instead of reading the dataset.",
    )
    parser.add_argument("--output-dir", default=None, help="Override the output directory.")
    args = parser.parse_args()
    run(
        args.config,
        max_samples=args.max_samples,
        smoke=args.smoke,
        synthetic=args.synthetic,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
