"""Benchmark ten disposable optimizer updates per model; never save weights."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

import torch


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(args):
    sys.path.insert(0, str(Path(args.source_dir).resolve()))
    from config import get_config
    from data.dataloader import get_dataloaders
    from evaluate_cartesian_mamba import circle_mask, load_weights
    from models import get_model
    from polar_geometry import DifferentiablePolarToCartesian

    directory = Path(args.results_dir).resolve()
    comparison = json.loads((directory / "comparison.json").read_text())
    timing = json.loads((directory / "timing.json").read_text())
    # Same scenes, batch size, optimizer and objective isolate compute costs.
    names = sorted(Path(args.runtime_root, "data/v3/buildingMap").glob("*.png"))[:32]
    if len(names) != 32:
        raise ValueError("Expected 32 benchmark scenes")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(42)
    report = {
        "measured_updates": 10,
        "warmup_updates": 2,
        "effective_batch": 32,
        "microbatch": 2,
        "gradient_accumulation": 16,
        "optimizer": "Fresh AdamW, LR 1e-5, weight decay 5e-5",
        "objective": "Identical FP32 outdoor-circle Cartesian MSE for every model",
        "precision": "FP16 AMP forward, FP32 reconstruction/loss, GradScaler",
        "gradient_clip_norm": 1.0,
        "device": torch.cuda.get_device_name(),
        "timed_scope": "Forward, reconstruction/loss, backward, clipping, AdamW and gradient reset. Inputs resident on GPU; no loading/transfers, validation or checkpoint saves.",
        "caveat": "Controlled compute benchmark on disposable weights, not historical training runtime; BatchNorm/dropout are in training mode. Same 32 scenes reused each update.",
        "scene_filenames": [path.name for path in names],
        "models": {},
    }
    for key, recorded in comparison["models"].items():
        checkpoint = Path(recorded["checkpoint"])
        before = file_hash(checkpoint)
        if before != recorded["checkpoint_sha256"]:
            raise ValueError("Unexpected checkpoint identity")
        config = get_config(str(directory / f"{key}-config.json"))
        _, loader = get_dataloaders(config)
        dataset = loader.dataset.dataset
        lookup = {name: index for index, name in enumerate(dataset.input_filenames)}
        polar = key == "polar_transformer"
        batches = []
        for offset in range(0, 32, 2):
            samples = [
                dataset[lookup[path.stem + "_unwrap.png" if polar else path.name]]
                for path in names[offset:offset + 2]
            ]
            batches.append(tuple(torch.stack([row[column] for row in samples]).to(device) for column in range(4)))
        del loader, dataset
        model = get_model(config).to(device)
        load_weights(model, checkpoint)
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=5e-5)
        scaler = torch.amp.GradScaler("cuda")
        wrapper = DifferentiablePolarToCartesian((256, 256)).to(device)
        circle = circle_mask(256, 256, device)
        durations = []
        losses = []
        print(f"Benchmarking {key}: 2 warm-up + 10 measured updates", flush=True)
        for iteration in range(12):
            torch.cuda.synchronize()
            started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss_sum = torch.zeros((), device=device)
            for inputs, _, targets, outdoor in batches:
                with torch.autocast("cuda", dtype=torch.float16):
                    predictions = model(inputs)
                with torch.autocast("cuda", enabled=False):
                    predictions = predictions.float()
                    if polar:
                        predictions = wrapper(predictions)
                    mask = outdoor.float() * circle
                    loss = ((predictions - targets.float()).square() * mask).sum() / mask.sum()
                scaler.scale(loss / 16).backward()
                loss_sum += loss.detach()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            before_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            if scaler.get_scale() < before_scale:
                raise RuntimeError(f"{key}: skipped update; cannot report ten successful iterations")
            if not torch.isfinite(loss_sum):
                raise ValueError("Nonfinite benchmark loss")
            if iteration >= 2:
                durations.append(elapsed)
                losses.append(loss_sum.item() / 16)
            print(f"{key}: update {iteration + 1}/12, {elapsed:.4f} s", flush=True)
        if file_hash(checkpoint) != before:
            raise RuntimeError("Saved checkpoint changed")
        result = {
            "training_seconds_per_update": statistics.mean(durations),
            "std_seconds_per_update": statistics.pstdev(durations),
            "measured_updates": len(durations), "seconds_per_update": durations,
            "losses": losses, "checkpoint_sha256": before,
            "checkpoint_unchanged": True,
        }
        report["models"][key] = result
        timing["models"][key]["training_seconds_per_update"] = result["training_seconds_per_update"]
        del model, optimizer, scaler, batches
        gc.collect()
        torch.cuda.empty_cache()
    timing["protocol"]["description"] = (
        "RTX 3090. Inference: synchronized FP16 AMP; batch sizes RadioUNet 32, PMNet 24, Mamba 4, polar Transformer 2; first batch excluded; no loading, transfers or metric calculation; polar reconstruction included. "
        "Training: mean of 10 optimizer updates after 2 warm-ups, microbatch 2 × accumulation 16 (effective batch 32), "
        "fresh AdamW, common FP32 outdoor-circle MSE, gradient clip 1. GPU-resident inputs; validation and saves excluded. "
        "Controlled disposable-weight benchmark, not historical training time."
    )
    timing["protocol"]["training_benchmark"] = {k: v for k, v in report.items() if k != "models"}
    timing["protocol"].pop("batch_size", None)
    timing["protocol"]["inference_batch_sizes"] = {
        key: comparison["protocol"]["samples"] - values["timed_images"]
        for key, values in timing["models"].items()
    }
    for name, value in (("training-benchmark.json", report), ("timing.json", timing)):
        path = directory / name
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--runtime-root", required=True)
    parser.add_argument("--results-dir", required=True)
    main(parser.parse_args())
