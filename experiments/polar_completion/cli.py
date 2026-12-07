"""Prepare/inspect without training; explicitly train or evaluate only on request."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import torch
from torch.utils.data import DataLoader

from .data import CompletionDataset, discover_pairs, make_manifest, read_manifest, scene_group
from .model import PolarCompletionNet
from .objective import CartesianMetrics, baseline_predictions, completion_loss, reconstruct


EXPERIMENT = Path(__file__).resolve().parent
ROOT = EXPERIMENT.parent.parent
DEFAULT_CONFIG = EXPERIMENT / "proposed_config.json"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    data = config["data"]
    for key in ("terrain_dir", "target_dir", "transmitter_dir", "prediction_dir", "transfer_prediction_dir"):
        if data.get(key):
            location = Path(data[key].replace("\\", os.sep))
            data[key] = str((ROOT / location).resolve())
    if data["coordinate_units"] not in ("canonical_pixels", "meters"):
        raise ValueError("Specify canonical_pixels or meters explicitly")
    if data["conditioning"] not in ("oracle", "predictions"):
        raise ValueError("Invalid conditioning mode")
    if not config["run_name"] or Path(config["run_name"]).name != config["run_name"]:
        raise ValueError("run_name must be a single directory name")
    if config["run_name"] in (".", "..") or any(c in config["run_name"] for c in "/\\:"):
        raise ValueError("Invalid run_name")
    training = config["training"]
    if training["precision"] not in ("float32", "amp_fp16"):
        raise ValueError("Unsupported training precision")
    if not (training["epochs"] > training["warmup_epochs"] >= 0):
        raise ValueError("Require epochs > warmup_epochs >= 0")
    if min(training["batch_size"], training["learning_rate"], training["gradient_clip"]) <= 0:
        raise ValueError("Batch size, learning rate, and gradient clip must be positive")
    if training["num_workers"] < 0 or training["weight_decay"] < 0:
        raise ValueError("Worker count and weight decay cannot be negative")
    if not 0 < training["min_lr_ratio"] <= 1:
        raise ValueError("min_lr_ratio must be in (0, 1]")
    if training.get("scheduler", "cosine") not in ("cosine", "validation_plateau"):
        raise ValueError("Unsupported scheduler")
    if training.get("scheduler") == "validation_plateau":
        if not (0 < training["minimum_learning_rate"] <= training["learning_rate"]):
            raise ValueError("Invalid minimum learning rate")
        if not (0 < training["plateau_factor"] < 1 and training["plateau_patience"] >= 0):
            raise ValueError("Invalid plateau schedule")
        if not 0 < training["minimum_epochs"] <= training["epochs"]:
            raise ValueError("Invalid minimum epoch count")
        if training["early_stopping_patience"] <= 0 or training["early_stopping_min_delta"] < 0:
            raise ValueError("Invalid early stopping settings")
    if config["loss"]["huber_beta"] <= 0 or min(
        config["loss"]["gradient_weight"], config["loss"]["cartesian_weight"],
        config["loss"].get("polar_weight", 1.0),
    ) < 0:
        raise ValueError("Invalid loss settings")
    return config


def run_dir(config):
    return EXPERIMENT / "artifacts" / config["run_name"]


def inventory(config):
    data = config["data"]
    names = discover_pairs(data["terrain_dir"], data["target_dir"])
    if data.get("transmitter_dir"):
        positions = {path.name for path in Path(data["transmitter_dir"]).glob("*.png")}
        if set(names) != positions:
            raise ValueError("Transmitter filenames must exactly match paired maps")
    path = run_dir(config) / "split.json"
    if path.exists():
        manifest = read_manifest(path, names)
        expected = make_manifest(
            names, config["split"]["seed"], config["split"]["validation_fraction"],
            config["split"]["test_fraction"],
        )
        if manifest != expected:
            raise ValueError("Saved split differs from configured split; use a new run_name")
        return manifest
    return make_manifest(
        names, config["split"]["seed"], config["split"]["validation_fraction"],
        config["split"]["test_fraction"],
    )


def dataset(config, manifest, split, transfer=False):
    task = config["task"]
    prefix = "transfer" if transfer else "train"
    data_config = dict(config["data"])
    if transfer and data_config["conditioning"] == "predictions":
        if not data_config.get("transfer_prediction_dir"):
            raise ValueError("Transfer conditioning requires explicit transfer_prediction_dir")
        data_config["prediction_dir"] = data_config["transfer_prediction_dir"]
    return CompletionDataset(
        manifest["splits"][split], data_config,
        task[f"{prefix}_inner_side"], task[f"{prefix}_outer_side"],
    )


def prepare(config):
    manifest = inventory(config)
    write_json(run_dir(config) / "split.json", manifest)
    summary = {
        "status": "prepared_only_no_training", "pair_sha256": manifest["pair_sha256"],
        "coordinate_units": config["data"]["coordinate_units"],
        "conditioning": config["data"]["conditioning"],
        "canonical_side": config["data"]["canonical_side"],
        "resampling": "One bilinear resize to canonical size; nested crops are NOT resized",
        "splits": {
            key: {"images": len(names), "terrain_groups": len({scene_group(n) for n in names})}
            for key, names in manifest["splits"].items()
        },
    }
    write_json(run_dir(config) / "preparation.json", summary)
    return summary


@torch.inference_mode()
def inspect(config, samples):
    if samples < 1:
        raise ValueError("Inspection requires at least one sample")
    manifest = inventory(config)
    torch.manual_seed(config["training"]["seed"])
    model = PolarCompletionNet(**config["model"]).eval()
    report = {"status": "untrained_forward_only", "parameters": sum(p.numel() for p in model.parameters())}
    # Inspect transfer geometry on TRAIN scenes; keep held-out test targets unexamined.
    for label, transfer in (("train_geometry", False), ("transfer_geometry", True)):
        source = dataset(config, manifest, "train", transfer)
        loader = DataLoader(torch.utils.data.Subset(source, range(min(samples, len(source)))), batch_size=1)
        shapes = []
        for batch in loader:
            prediction = model(batch["inputs"])
            cartesian = reconstruct(prediction, batch, source.geometry)
            if not torch.isfinite(prediction).all() or not torch.isfinite(cartesian).all():
                raise ValueError("Nonfinite untrained forward pass")
            known = batch["inputs"][:, 2:3].bool()
            if not torch.equal(prediction[known], batch["inputs"][:, 1:2][known]):
                raise ValueError("Model altered the known inner prediction")
            shapes.append({
                "name": batch["name"][0], "inputs": list(batch["inputs"].shape),
                "polar_output": list(prediction.shape), "cartesian_output": list(cartesian.shape),
                "valid_annulus_pixels": int(batch["cart_mask"].sum()),
            })
        report[label] = shapes
    write_json(run_dir(config) / "inspection.json", report)
    return report


def to_device(batch, device):
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}


def make_loader(source, config, shuffle=False, seed=None):
    settings = config["training"]
    generator = torch.Generator().manual_seed(settings["seed"] if seed is None else seed)
    return DataLoader(
        source, batch_size=settings["batch_size"], shuffle=shuffle,
        num_workers=settings["num_workers"], generator=generator,
        pin_memory=settings["device"].startswith("cuda"),
    )


@torch.inference_mode()
def evaluate_loader(model, loader, device, db_scale=None):
    model.eval()
    source = loader.dataset
    metrics = CartesianMetrics(source.geometry, source.inner_radius, db_scale)
    samples = 0
    for batch in loader:
        batch = to_device(batch, device)
        prediction = model(batch["inputs"])
        candidates = {"network": prediction, **baseline_predictions(batch["inputs"])}
        if model.residual_prediction:
            candidates["distance_anchor"] = model.distance_baseline(batch["inputs"])
        for name, polar in candidates.items():
            metrics.add(name, reconstruct(polar, batch, source.geometry), batch["cart_target"], batch["cart_mask"])
        samples += batch["inputs"].shape[0]
    if samples == 0:
        raise ValueError("Empty evaluation loader")
    return {"samples": samples, "metrics": metrics.result()}


def learning_rate_factor(epoch, settings):
    warmup = settings["warmup_epochs"]
    if epoch < warmup:
        return (epoch + 1) / warmup
    progress = (epoch - warmup) / max(1, settings["epochs"] - warmup - 1)
    floor = settings["min_lr_ratio"]
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


class ValidationConvergence:
    def __init__(self, minimum_epochs, patience, min_delta):
        self.minimum_epochs = minimum_epochs
        self.patience = patience
        self.min_delta = min_delta
        self.reference = math.inf
        self.stale_epochs = 0

    def update(self, epoch, score):
        if not math.isfinite(score):
            raise FloatingPointError("Nonfinite validation metric")
        if score < self.reference - self.min_delta:
            self.reference = score
            self.stale_epochs = 0
        else:
            self.stale_epochs += 1
        return epoch >= self.minimum_epochs and self.stale_epochs >= self.patience

    def state_dict(self):
        return {"reference": self.reference, "stale_epochs": self.stale_epochs}

    def load_state_dict(self, state):
        self.reference = state["reference"]
        self.stale_epochs = state["stale_epochs"]


def train(config, resume=False):
    settings = config["training"]
    device = torch.device(settings["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; choose CPU explicitly for CPU training")
    amp = settings["precision"] == "amp_fp16"
    if amp and device.type != "cuda":
        raise ValueError("amp_fp16 training requires CUDA")
    random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    directory = run_dir(config)
    if not resume and any((directory / name).exists() for name in ("last.pt", "best.pt", "training_config.json")):
        raise FileExistsError("Existing training run; use --resume or a new run_name")
    manifest = inventory(config)
    train_source = dataset(config, manifest, "train")
    validation_loader = make_loader(dataset(config, manifest, "validation"), config)
    model = PolarCompletionNet(**config["model"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    plateau = settings.get("scheduler") == "validation_plateau"
    scheduler = None
    convergence = None
    if plateau:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=settings["plateau_factor"],
            patience=settings["plateau_patience"], threshold=settings["early_stopping_min_delta"],
            threshold_mode="abs", min_lr=settings["minimum_learning_rate"],
        )
        convergence = ValidationConvergence(
            settings["minimum_epochs"], settings["early_stopping_patience"],
            settings["early_stopping_min_delta"],
        )
    start, best, history = 0, math.inf, []
    successful_updates = 0
    skipped_updates = 0
    if resume:
        checkpoint = torch.load(directory / "last.pt", map_location=device, weights_only=True)
        if checkpoint["config"] != config or checkpoint["manifest"] != manifest:
            raise ValueError("Resume config or dataset split differs from checkpoint")
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        if plateau:
            scheduler.load_state_dict(checkpoint["scheduler"])
            convergence.load_state_dict(checkpoint["convergence"])
        successful_updates = checkpoint["successful_updates"]
        skipped_updates = checkpoint["skipped_updates"]
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_rng"]])
        start, best, history = checkpoint["epoch"] + 1, checkpoint["best"], checkpoint["history"]
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "split.json", manifest)
    write_json(directory / "training_config.json", config)
    stop_reason = "epoch_guard_reached" if plateau else "fixed_budget_complete"
    for epoch in range(start, settings["epochs"]):
        model.train()
        if not plateau or epoch <= settings["warmup_epochs"]:
            factor = min(1.0, (epoch + 1) / max(1, settings["warmup_epochs"])) if plateau else learning_rate_factor(epoch, settings)
            for group in optimizer.param_groups:
                group["lr"] = settings["learning_rate"] * factor
        lr = optimizer.param_groups[0]["lr"]
        started = time.monotonic()
        total_loss, total_samples = 0.0, 0
        consecutive_skips = 0
        loader = make_loader(train_source, config, shuffle=True, seed=settings["seed"] + epoch)
        for batch_index, batch in enumerate(loader):
            batch = to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                prediction = model(batch["inputs"])
            # Geometry and small regression errors stay in float32 even under AMP.
            loss, _ = completion_loss(prediction.float(), batch, train_source.geometry, config["loss"])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"], error_if_nonfinite=not amp)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < previous_scale:
                skipped_updates += 1
                consecutive_skips += 1
                print(json.dumps({
                    "event": "amp_overflow_update_skipped", "epoch": epoch + 1,
                    "batch": batch_index + 1, "scale": scaler.get_scale(),
                }), flush=True)
                if consecutive_skips >= 16:
                    raise FloatingPointError("Sixteen consecutive AMP updates overflowed")
                continue
            consecutive_skips = 0
            successful_updates += 1
            count = batch["inputs"].shape[0]
            total_loss += loss.item() * count
            total_samples += count
            if (batch_index + 1) % 100 == 0:
                progress = {
                    "epoch": epoch + 1, "batches": batch_index + 1, "total_batches": len(loader),
                    "successful_updates": successful_updates, "lr": lr,
                    "train_loss_so_far": total_loss / total_samples,
                    "elapsed_epoch_seconds": time.monotonic() - started,
                }
                write_json(directory / "progress.json", progress)
                print(json.dumps(progress), flush=True)
        validation = evaluate_loader(model, validation_loader, device, config["data"]["db_scale"])
        if total_samples == 0:
            raise FloatingPointError("Epoch completed without a successful optimizer update")
        score = validation["metrics"]["network"]["annulus"]["rmse_normalized"]
        should_stop = False
        if plateau:
            if epoch + 1 >= settings["warmup_epochs"]:
                scheduler.step(score)
            should_stop = convergence.update(epoch + 1, score)
        row = {
            "epoch": epoch + 1, "lr": lr, "train_loss": total_loss / total_samples,
            "validation": validation, "epoch_seconds": time.monotonic() - started,
            "successful_updates": successful_updates,
            "skipped_updates": skipped_updates,
            "stale_validation_epochs": convergence.stale_epochs if convergence else None,
        }
        history.append(row)
        if score < best:
            best = score
            save_checkpoint(directory / "best.pt", {
                "model": model.state_dict(), "config": config, "manifest": manifest,
                "epoch": epoch, "validation_rmse": best,
            })
        save_checkpoint(directory / "last.pt", {
            "model": model.state_dict(), "config": config, "manifest": manifest,
            "epoch": epoch, "best": best, "history": history,
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler else None,
            "convergence": convergence.state_dict() if convergence else None,
            "successful_updates": successful_updates,
            "skipped_updates": skipped_updates,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        })
        write_json(directory / "history.json", history)
        print(json.dumps({
            "epoch": epoch + 1, "validation_annulus_rmse": score, "lr": lr,
            "epoch_seconds": row["epoch_seconds"],
            "stale_validation_epochs": row["stale_validation_epochs"],
        }), flush=True)
        if should_stop:
            stop_reason = "validation_plateau"
            break
    result = {
        "status": "converged" if stop_reason == "validation_plateau" else "budget_complete",
        "stop_reason": stop_reason, "best_validation_rmse": best,
        "epochs": len(history), "successful_updates": successful_updates,
        "skipped_updates": skipped_updates,
    }
    write_json(directory / "training_result.json", result)
    return result


def evaluate(config, stage, checkpoint_path=None):
    if stage not in ("in-scale", "transfer"):
        raise ValueError("Evaluation stage must be in-scale or transfer")
    destination = run_dir(config) / f"test-{stage}.json"
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite held-out result: {destination}")
    checkpoint_path = Path(checkpoint_path) if checkpoint_path else run_dir(config) / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["config"] != config:
        raise ValueError("Evaluation must use the checkpoint's unmodified experiment config")
    manifest = inventory(config)
    if manifest != checkpoint["manifest"]:
        raise ValueError("Evaluation dataset/split differs from the training checkpoint")
    source = dataset(config, manifest, "test", transfer=stage == "transfer")
    device = torch.device(config["training"]["device"])
    model = PolarCompletionNet(**config["model"]).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    result = evaluate_loader(model, make_loader(source, config), device, config["data"]["db_scale"])
    result.update({
        "stage": stage, "split": "held_out_test", "conditioning": config["data"]["conditioning"],
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
        "pair_sha256": manifest["pair_sha256"],
        "inner_side": source.inner_radius * 2, "outer_side": source.geometry.side,
    })
    write_json(destination, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("prepare", help="Save grouped splits only; no model optimization")
    inspection = subparsers.add_parser("inspect", help="Check data and untrained forward shapes only")
    inspection.add_argument("--samples", type=int, default=2)
    training = subparsers.add_parser("train", help="Explicitly start training (not run during setup)")
    training.add_argument("--resume", action="store_true")
    evaluation = subparsers.add_parser("evaluate", help="Evaluate frozen checkpoint on held-out scenes")
    evaluation.add_argument("--stage", choices=("in-scale", "transfer"), required=True)
    evaluation.add_argument("--checkpoint", type=Path)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.command == "prepare":
        result = prepare(config)
    elif args.command == "inspect":
        result = inspect(config, args.samples)
    elif args.command == "train":
        result = train(config, args.resume)
    else:
        result = evaluate(config, args.stage, args.checkpoint)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
