"""Shared, resumable optimizer and frozen evaluation for the v2 study."""

import hashlib
import copy
import json
import math
import random
import time

import torch
import torch.nn.functional as F

from .. import cli
from ..objective import CartesianMetrics, completion_loss, reconstruct
from ..run_improvements import mirror_directory
from .data import LocalDataset
from .model import LocalBandNet


def dataset(config, manifest, split, side=None, training=False, epoch=0):
    side = config["protocol"]["training_outer_side"] if side is None else side
    return LocalDataset(manifest["splits"][split], config["data"], side,
                        known_side=config["protocol"].get("known_side", 0),
                        prediction_dir=config["protocol"].get("prediction_dir"),
                        training=training, epoch=epoch)


def loss_for(prediction, batch, geometry, settings):
    objective_inputs = torch.zeros_like(batch["inputs"][:, :3])
    if batch["inputs"].shape[1] == 7:
        objective_inputs[:, 2:3] = batch["inputs"][:, 6:7]
    return completion_loss(prediction.float(), {**batch, "inputs": objective_inputs}, geometry, settings)


def training_prediction(model, batch, geometry, outer):
    """Actually stop recurrence; padding only supplies the fixed loss grid."""
    if not 0 < outer <= geometry.radius or outer % model.core:
        raise ValueError("Training stop must be an aligned radius inside the supplied map")
    prediction = model(batch["inputs"][:, :, :outer + 1])
    batch["cart_mask"] = batch["cart_mask"] * (geometry.cart_radius.to(device=prediction.device) < outer)
    batch["polar_mask"] = batch["polar_mask"] * (geometry.radii.to(device=prediction.device)[:, None] < outer)[None]
    return F.pad(prediction, (0, 0, 0, geometry.radius - outer), mode="replicate")


@torch.inference_mode()
def evaluate(model, source, config, detailed=False):
    model.eval()
    geometry = source.geometry
    radius = geometry.cart_radius.cuda()[None]
    known_radius = source.known_side // 2
    regions = {"in_extent": (32, 64), "full_disk": (0, geometry.radius)}
    if geometry.radius > 64:
        regions.update(beyond_extent=(64, 128), fourfold=(32, 128))
    regions = {name: (max(lo, known_radius), hi) for name, (lo, hi) in regions.items()
               if max(lo, known_radius) < hi <= geometry.radius}
    metrics = {name: CartesianMetrics(geometry, lo, 87.0) for name, (lo, _) in regions.items()}
    group_totals = {name: {} for name in regions}
    absolute_totals = {name: 0.0 for name in regions}
    histograms = {name: torch.zeros(4000, device="cuda", dtype=torch.float64) for name in regions}
    samples, started = 0, time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for batch in cli.make_loader(source, config):
        batch = cli.to_device(batch, "cuda")
        prediction = reconstruct(model(batch["inputs"]), batch, geometry)
        error = prediction.float() - batch["cart_target"]
        for name, (lo, hi) in regions.items():
            mask = batch["cart_mask"] * (radius >= lo) * (radius < hi)
            metrics[name].add("network", prediction, batch["cart_target"], mask)
            if detailed:
                selected = (error.abs() * 87)[mask.bool()]
                if (selected >= 200).any():
                    raise FloatingPointError("Absolute error exceeds declared 200 dB diagnostic histogram")
                absolute_totals[name] += selected.sum(dtype=torch.float64).item()
                histograms[name] += torch.bincount((selected / 0.05).long(), minlength=4000)
                squared = (error.square() * mask).sum((1, 2, 3), dtype=torch.float64).tolist()
                counts = mask.sum((1, 2, 3)).tolist()
                for filename, sse, count in zip(batch["name"], squared, counts):
                    group = filename.split("_", 1)[0]
                    sums = group_totals[name].setdefault(group, [0.0, 0])
                    sums[0] += sse
                    sums[1] += int(count)
        samples += len(batch["name"])
    result = {"samples": samples, "seconds": time.monotonic() - started,
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "regions": {name: metric.result()["network"] for name, metric in metrics.items()}}
    if detailed:
        for name, values in result["regions"].items():
            count = values["annulus"]["valid_pixels"]
            cumulative = histograms[name].cumsum(0)
            values["annulus"]["mae_db"] = absolute_totals[name] / count
            for percentile in (90, 95):
                index = torch.searchsorted(cumulative, cumulative.new_tensor(count * percentile / 100)).item()
                values["annulus"][f"p{percentile}_absolute_error_db_approx"] = (index + 0.5) * 0.05
            values["percentile_bin_width_db"] = 0.05
        result["terrain_group_sse_count"] = group_totals
    return result


def load_best(config):
    path = cli.run_dir(config) / "best.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["config"] != config:
        raise ValueError("Frozen checkpoint configuration mismatch")
    model = LocalBandNet(**config["model"]).cuda()
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval().requires_grad_(False)
    return model, checkpoint, hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_report(config, manifest, split, side=256, conditioning=None, prediction_dir=None):
    actual = config["data"]["conditioning"] if conditioning is None else conditioning
    suffix = f"-{actual}" if config["protocol"].get("known_side") else ""
    path = cli.run_dir(config) / f"{split}-{side}{suffix}.json"
    model, checkpoint, signature = load_best(config)
    if checkpoint["manifest"] != manifest:
        raise ValueError("Frozen evaluation split differs from training")
    if path.exists():
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["checkpoint_sha256"] != signature:
            raise ValueError("Saved evaluation is from another checkpoint")
        return report
    evaluation_config = copy.deepcopy(config)
    if conditioning is not None:
        if conditioning not in ("oracle", "predictions"):
            raise ValueError("Invalid evaluation conditioning")
        if conditioning == "predictions" and not prediction_dir:
            raise ValueError("Prediction-conditioned evaluation requires a verified cache")
        evaluation_config["protocol"]["prediction_dir"] = prediction_dir if conditioning == "predictions" else None
    result = evaluate(model, dataset(evaluation_config, manifest, split, side), config, detailed=True)
    result.update(run=config["run_name"], checkpoint_sha256=signature, best_epoch=checkpoint["epoch"] + 1,
                  pair_sha256=manifest["pair_sha256"], split=split, side=side,
                  training_outer_side=config["protocol"]["training_outer_side"],
                  known_side=config["protocol"].get("known_side", 0),
                  conditioning=actual,
                  note="Test terrains were inspected in earlier studies; not a new untouched holdout")
    cli.write_json(path, result)
    return result


def train(config, manifest, mirror):
    directory, settings = cli.run_dir(config), config["training"]
    result_path = directory / "training_result.json"
    if result_path.exists():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result["status"] != "converged":
            raise RuntimeError("An existing run exhausted its guard")
        return result
    random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    model = LocalBandNet(**config["model"]).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    precision = settings["precision"]
    if precision not in ("amp_fp16", "amp_bf16"):
        raise ValueError("Training requires an explicit supported AMP precision")
    dtype = torch.bfloat16 if precision == "amp_bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "amp_fp16")
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=settings["plateau_factor"], patience=settings["plateau_patience"],
        threshold=settings["early_stopping_min_delta"], threshold_mode="abs", min_lr=settings["minimum_learning_rate"])
    convergence = cli.ValidationConvergence(settings["minimum_epochs"], settings["early_stopping_patience"], settings["early_stopping_min_delta"])
    validation = dataset(config, manifest, "validation")
    history, best, updates, skipped, start = [], math.inf, 0, 0, 0
    last = directory / "last.pt"
    if last.exists():
        previous = torch.load(last, map_location="cuda", weights_only=True)
        if previous["config"] != config or previous["manifest"] != manifest:
            raise ValueError("Resume configuration or split changed")
        model.load_state_dict(previous["model"], strict=True)
        optimizer.load_state_dict(previous["optimizer"])
        scaler.load_state_dict(previous["scaler"])
        scheduler.load_state_dict(previous["scheduler"])
        convergence.load_state_dict(previous["convergence"])
        torch.set_rng_state(previous["torch_rng"].cpu())
        torch.cuda.set_rng_state_all([rng.cpu() for rng in previous["cuda_rng"]])
        history, best = previous["history"], previous["best"]
        updates, skipped, start = previous["updates"], previous["skipped"], previous["epoch"] + 1
    stop = False
    for epoch in range(start, settings["epochs"]):
        started = time.monotonic()
        model.train()
        if epoch < settings["warmup_epochs"]:
            for group in optimizer.param_groups:
                group["lr"] = settings["learning_rate"] * (epoch + 1) / settings["warmup_epochs"]
        lr = optimizer.param_groups[0]["lr"]
        source = dataset(config, manifest, "train", training=True, epoch=epoch)
        loader = cli.make_loader(source, config, shuffle=True, seed=settings["seed"] + epoch)
        accumulation = settings["gradient_accumulation"]
        if len(loader) % accumulation:
            raise ValueError("Dataset batching must form complete gradient-accumulation groups")
        total_loss, samples, consecutive_skips = 0.0, 0, 0
        optimizer.zero_grad(set_to_none=True)
        for index, batch in enumerate(loader):
            batch = cli.to_device(batch, "cuda")
            outer = (80, 96, 112, 128)[(index + epoch) % 4] if source.geometry.side == 256 else source.geometry.radius
            with torch.autocast("cuda", dtype=dtype):
                prediction = training_prediction(model, batch, source.geometry, outer)
            loss, _ = loss_for(prediction, batch, source.geometry, config["loss"])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            scaler.scale(loss / accumulation).backward()
            total_loss += loss.item() * len(batch["name"])
            samples += len(batch["name"])
            if (index + 1) % accumulation == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"],
                                              error_if_nonfinite=precision == "amp_bf16")
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale() < previous_scale:
                    skipped += 1
                    consecutive_skips += 1
                    print(json.dumps({"event": "amp_overflow_update_skipped", "run": config["run_name"],
                                      "epoch": epoch + 1, "batch": index + 1, "scale": scaler.get_scale()}), flush=True)
                    if consecutive_skips >= 16:
                        raise FloatingPointError("Sixteen consecutive optimizer updates overflowed")
                else:
                    consecutive_skips = 0
                    updates += 1
            if (index + 1) % 200 == 0:
                progress = {"run": config["run_name"], "epoch": epoch + 1, "batch": index + 1,
                            "train_loss": total_loss / samples, "updates": updates,
                            "elapsed_seconds": time.monotonic() - started}
                cli.write_json(directory / "progress.json", progress)
                print(json.dumps(progress), flush=True)
        if not samples or updates == (history[-1]["updates"] if history else 0):
            raise FloatingPointError("Epoch completed without successful updates")
        validation_report = evaluate(model, validation, config)
        metric = config["protocol"]["selection_region"]
        score = validation_report["regions"][metric]["annulus"]["rmse_normalized"]
        if epoch + 1 >= settings["warmup_epochs"]:
            scheduler.step(score)
        stop = convergence.update(epoch + 1, score)
        history.append({"epoch": epoch + 1, "lr": lr, "train_loss": total_loss / samples,
                        "validation": validation_report, "epoch_seconds": time.monotonic() - started,
                        "updates": updates, "skipped": skipped, "stale_epochs": convergence.stale_epochs})
        payload = {"model": model.state_dict(), "config": config, "manifest": manifest, "epoch": epoch}
        if score < best:
            best = score
            cli.save_checkpoint(directory / "best.pt", {**payload, "validation_rmse": best})
        cli.save_checkpoint(last, {**payload, "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                                  "scheduler": scheduler.state_dict(), "convergence": convergence.state_dict(),
                                  "history": history, "best": best, "updates": updates, "skipped": skipped,
                                  "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()})
        cli.write_json(directory / "history.json", history)
        mirror_directory(directory, mirror)
        print(json.dumps({"event": "epoch_complete", "run": config["run_name"], "epoch": epoch + 1,
                          "validation_rmse_db": score * 87, "seconds": history[-1]["epoch_seconds"],
                          "stale_epochs": convergence.stale_epochs}), flush=True)
        if stop:
            break
    result = {"status": "converged" if stop else "guard_exhausted", "epochs": len(history),
              "best_validation_rmse": best, "successful_updates": updates, "skipped_updates": skipped}
    cli.write_json(result_path, result)
    mirror_directory(directory, mirror)
    if not stop:
        raise RuntimeError("Epoch guard reached without convergence")
    return result
