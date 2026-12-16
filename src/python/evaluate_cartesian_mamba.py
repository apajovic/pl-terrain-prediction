"""Strict checkpoint evaluation on original Cartesian images; no polar transforms."""

import argparse
from collections.abc import Mapping
import hashlib
import json
import math
from pathlib import Path
import time

import torch

from config import get_config
from data.dataloader import ImageToImageDataset, get_dataloaders
from models import get_model
from run_polar_hybrid_experiments import write_json
from train import autocast_context


def load_weights(model, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise ValueError("Expected a model state dictionary or checkpoint mapping")
    state = checkpoint.get("model_state", checkpoint.get("state_dict", checkpoint))
    if not isinstance(state, Mapping) or not state:
        raise ValueError("Checkpoint does not contain model weights")
    for prefix in ("module.", "model."):
        if all(key.startswith(prefix) for key in state):
            state = {key[len(prefix):]: value for key, value in state.items()}
    model.load_state_dict(state, strict=True)


def circle_mask(height, width, device):
    yy, xx = torch.meshgrid(
        torch.arange(height, device=device),
        torch.arange(width, device=device),
        indexing="ij",
    )
    radius = min(height, width) / 2.0
    return (
        (yy - height / 2.0).square() + (xx - width / 2.0).square()
        <= radius ** 2
    )[None, None]


@torch.inference_mode()
def evaluate_loader(model, loader, device, amp_enabled=False):
    model.eval()
    sums = torch.zeros(3, dtype=torch.float64, device=device)
    counts = torch.zeros_like(sums)
    samples = 0
    inference_seconds = 0.0
    for inputs, _, targets, outdoor in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        outdoor = outdoor.to(device, non_blocking=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        with autocast_context(device, amp_enabled, torch.float16):
            predictions = model(inputs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        inference_seconds += time.perf_counter() - started
        if predictions.shape != targets.shape:
            raise ValueError("Prediction and Cartesian target shapes differ")
        if not torch.isfinite(predictions).all():
            raise ValueError("Checkpoint produced nonfinite predictions")
        error = (predictions.float() - targets.float()).square()
        circle = circle_mask(*targets.shape[-2:], device)
        masks = (torch.ones_like(outdoor), outdoor, outdoor * circle)
        for index, mask in enumerate(masks):
            sums[index] += (error * mask).sum(dtype=torch.float64)
            counts[index] += mask.sum(dtype=torch.float64)
        samples += len(inputs)
        if samples % 512 == 0:
            print(f"Evaluated {samples}/{len(loader.dataset)} images", flush=True)
    if samples == 0 or not torch.all(counts > 0):
        raise ValueError("Evaluation has no samples or no valid pixels")
    values = (sums / counts).cpu().tolist()
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Evaluation produced nonfinite metrics")
    result = {
        "samples": samples,
        "inference_seconds": inference_seconds,
        "inference_ms_per_image": 1000 * inference_seconds / samples,
    }
    for name, value, count in zip(
        ("all_pixels", "outdoor", "masked_cartesian"), values, counts.cpu().tolist()
    ):
        result[name] = {
            "mse": value, "rmse": math.sqrt(value),
            "rmse_db": math.sqrt(value) * 87.0, "valid_pixels": int(count),
        }
    return result


def align_validation_split(loader, reference_loader, reference):
    reference_dataset = reference_loader.dataset.dataset
    reference_names = [
        reference_dataset.input_filenames[index]
        for index in reference_loader.dataset.indices
    ]
    signature = hashlib.sha256("\n".join(reference_names).encode()).hexdigest()
    if signature != reference.get("validation_split_sha256"):
        raise ValueError("Reference config does not reproduce the saved validation split")
    names = [ImageToImageDataset._cartesian_filename(name) for name in reference_names]
    if len(set(names)) != len(names):
        raise ValueError("Reference split maps multiple samples to the same Cartesian image")
    dataset = loader.dataset.dataset
    indices = {name: index for index, name in enumerate(dataset.input_filenames)}
    missing = set(names) - indices.keys()
    if missing:
        raise ValueError(f"Reference split has {len(missing)} missing Cartesian images")
    loader.dataset.indices = [indices[name] for name in names]
    return names


def evaluate(
    config, checkpoint_path=None, output_path=None, reference_result=None,
    reference_config=None,
):
    path = Path(checkpoint_path or config.get("evaluation.model_path"))
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}; refusing random initialization")
    if not config.get("data.skip_preprocess", False) or config.get("wrap", False):
        raise ValueError("Cartesian evaluation requires skip_preprocess=true and wrap=false")
    precision = config.get("evaluation.precision", "float32")
    if precision not in ("float32", "amp_fp16"):
        raise ValueError("Evaluation precision must be float32 or amp_fp16")
    device = torch.device(config.get("training.device", "cpu"))
    model = get_model(config)
    load_weights(model, path)
    model.to(device)
    _, loader = get_dataloaders(config)
    dataset = loader.dataset.dataset
    if dataset.input_filenames != dataset.target_filenames:
        raise ValueError("Input and target filenames must match exactly")
    if reference_config and not reference_result:
        raise ValueError("A reference result is required with a reference config")
    reference = None
    if reference_result:
        with open(reference_result, encoding="utf-8") as handle:
            reference = json.load(handle)
    if reference_config:
        _, reference_loader = get_dataloaders(get_config(reference_config))
        align_validation_split(loader, reference_loader, reference)
    names = [dataset.input_filenames[index] for index in loader.dataset.indices]
    split_hash = hashlib.sha256("\n".join(names).encode()).hexdigest()
    polar_names = [name.removesuffix(".png") + "_unwrap.png" for name in names]
    polar_hash = hashlib.sha256("\n".join(polar_names).encode()).hexdigest()
    if reference_result:
        if reference.get("validation_split_sha256") not in (split_hash, polar_hash):
            raise ValueError("Cartesian evaluation does not match the reference validation split")
    started = time.perf_counter()
    metrics = evaluate_loader(
        model, loader, device,
        amp_enabled=device.type == "cuda" and precision == "amp_fp16",
    )
    result = {
        "status": "complete", "checkpoint": str(path.resolve()),
        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "model": config.get("model"),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "input_domain": "cartesian", "wrapping_applied": False,
        "precision": precision, "validation_split_sha256": split_hash,
        "equivalent_polar_validation_split_sha256": polar_hash,
        "reference_result": reference_result,
        "reference_config": reference_config,
        "validation_filenames": names,
        "split_caveat": (
            "Image-level validation split, not an untouched or map-held-out test set; "
            "historical checkpoint training membership is not recoverable."
        ),
        "target_preprocessing": "grayscale/255, tensor bilinear antialiased resize to Cartesian size",
        "prediction_postprocessing": "none; no clipping or per-image normalization",
        "db_scale": 87.0, "metrics": metrics,
        "elapsed_seconds": time.perf_counter() - started,
    }
    destination = output_path or config.get("evaluation.output_path")
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    write_json(str(destination), result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--output")
    parser.add_argument("--reference-result")
    parser.add_argument("--reference-config")
    args = parser.parse_args()
    evaluate(
        get_config(args.config), args.checkpoint, args.output, args.reference_result,
        args.reference_config,
    )


if __name__ == "__main__":
    main()
