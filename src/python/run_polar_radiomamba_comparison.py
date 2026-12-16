"""Train both polar architectures to convergence and compare best checkpoints."""

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import time

import torch

from config import Config, get_config
from data.dataloader import get_dataloaders, get_tensor_sizes
from models import get_model
from polar_geometry import DifferentiablePolarToCartesian
from run_polar_hybrid_experiments import write_json
from train import (
    TerrainRegressionLoss,
    autocast_context,
    build_optimizer,
    load_model_state,
    model_state_dict,
    resume_training,
    save_training_checkpoint,
    train_one_epoch,
    unpack_batch,
    validate,
)
from utils import set_seed


def run_config(base, specification):
    config = Config()
    config.config = copy.deepcopy(base.as_dict())
    config.config["model"] = copy.deepcopy(specification["model"])
    output = os.path.join(base.get("comparison.output_dir"), specification["id"])
    config.set("training.model_out", os.path.join(output, "best.pth"))
    config.set("training.checkpoint_path", os.path.join(output, "last.pt"))
    return config


def config_signature(config):
    return hashlib.sha256(
        json.dumps(config.as_dict(), sort_keys=True).encode("utf-8")
    ).hexdigest()


def load_result(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def split_signature(loader):
    dataset = loader.dataset
    names = [
        dataset.dataset.input_filenames[index]
        for index in dataset.indices
    ]
    return hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()


def save_best(path, model):
    temporary = path + ".tmp"
    torch.save(model_state_dict(model), temporary)
    os.replace(temporary, path)


@torch.inference_mode()
def evaluate_best(model, loader, device, output_size, amp_enabled):
    wrapper = DifferentiablePolarToCartesian(output_size).to(device)
    squared_error_sum = 0.0
    valid_count = 0.0
    image_errors = []
    polar_error_sum = 0.0
    polar_count = 0
    inference_seconds = 0.0
    model.eval()
    for batch in loader:
        inputs, targets, cartesian, building_valid = unpack_batch(batch)
        inputs = inputs.to(device)
        targets = targets.to(device)
        cartesian = cartesian.to(device)
        building_valid = building_valid.to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        with autocast_context(device, amp_enabled, torch.float16):
            predictions = model(inputs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        inference_seconds += time.perf_counter() - started
        wrapped = wrapper(predictions.float())
        mask = building_valid * wrapper.circle_mask
        error = ((wrapped - cartesian).square() * mask).flatten(1)
        counts = mask.flatten(1).sum(1, dtype=torch.float64)
        if torch.any(counts <= 0):
            raise ValueError("Validation image has no valid Cartesian pixels")
        sums = error.sum(1, dtype=torch.float64)
        squared_error_sum += sums.sum().item()
        valid_count += counts.sum().item()
        image_errors.extend((sums / counts).cpu().tolist())
        polar_error_sum += (
            predictions.float() - targets
        ).square().sum(dtype=torch.float64).item()
        polar_count += targets.numel()
    values = torch.tensor(image_errors, dtype=torch.float64)
    mse = squared_error_sum / valid_count
    return {
        "masked_cartesian_mse": mse,
        "masked_cartesian_rmse": math.sqrt(mse),
        "per_image_mse_mean": values.mean().item(),
        "per_image_mse_p95": torch.quantile(values, 0.95).item(),
        "polar_mse": polar_error_sum / polar_count,
        "validation_samples": len(image_errors),
        "valid_pixels": int(valid_count),
        "inference_seconds": inference_seconds,
        "inference_ms_per_image": 1000.0 * inference_seconds / len(image_errors),
    }


def train_run(base, specification, expected_validation_hash=None):
    config = run_config(base, specification)
    run_id = specification["id"]
    output_dir = os.path.dirname(config.get("training.checkpoint_path"))
    os.makedirs(output_dir, exist_ok=True)
    result_path = os.path.join(output_dir, "result.json")
    signature = config_signature(config)
    existing = load_result(result_path)
    if existing and existing["config_signature"] != signature:
        raise ValueError(f"{run_id}: existing result belongs to a different config")
    if existing and expected_validation_hash is not None and (
        existing["validation_split_sha256"] != expected_validation_hash
    ):
        raise ValueError(f"{run_id}: predecessor validation split mismatch")
    if existing and existing["status"] == "complete":
        print(f"[{run_id}] already complete", flush=True)
        return existing
    set_seed(int(config.get("training.seed")))
    device = torch.device(config.get("training.device"))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    train_loader, val_loader = get_dataloaders(config)
    validation_hash = split_signature(val_loader)
    if expected_validation_hash is not None and validation_hash != expected_validation_hash:
        raise ValueError(f"{run_id}: predecessor validation split mismatch")
    model = get_model(config).to(device)
    optimizer = build_optimizer(model, config)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(config.get("comparison.lr_factor")),
        patience=int(config.get("comparison.lr_patience")),
        min_lr=float(config.get("comparison.min_lr")),
    )
    amp_enabled = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    _, output_size = get_tensor_sizes(config)
    criterion = TerrainRegressionLoss(
        **config.get("training.loss"),
        cartesian_output_size=output_size,
    )
    metric = TerrainRegressionLoss(
        polar_weight=0.0,
        cartesian_weight=1.0,
        cartesian_output_size=output_size,
    )
    checkpoint_path = config.get("training.checkpoint_path")
    block, best, resumed_path, step, state = resume_training(
        checkpoint_path,
        None,
        model,
        optimizer,
        scheduler,
        scaler,
        device,
        return_training_state=True,
    )
    if resumed_path:
        if state.get("config_signature") != signature:
            raise ValueError(f"{run_id}: checkpoint configuration mismatch")
        if state.get("validation_split_sha256") != validation_hash:
            raise ValueError(f"{run_id}: checkpoint validation split mismatch")
        torch.set_rng_state(state["torch_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(
                [value.cpu() for value in state["cuda_rng"]]
            )
        train_loader.generator.set_state(state["loader_rng"].cpu())
    checks_without_improvement = int(state.get("checks_without_improvement", 0))
    history = state.get("history", [])
    prior_elapsed = float(state.get("elapsed_seconds", 0.0))
    started = time.perf_counter()
    configured_budget = config.get("comparison.max_optimizer_steps")
    budget = math.inf if configured_budget is None else int(configured_budget)
    budget_label = "plateau" if math.isinf(budget) else str(budget)
    interval = int(config.get("comparison.validation_interval_steps"))
    patience = int(config.get("comparison.early_stopping_patience"))
    if min(budget, interval, patience) < 1:
        raise ValueError("Budget, validation interval, and patience must be positive")
    parameter_count = sum(p.numel() for p in model.parameters())
    print(
        f"[{run_id}] parameters={parameter_count:,}; step={step}/{budget_label}; "
        f"resume={resumed_path}; validation_split={validation_hash}",
        flush=True,
    )
    write_json(os.path.join(output_dir, "config.json"), config.as_dict())
    write_json(result_path, {
        "run_id": run_id,
        "status": "running",
        "config_signature": signature,
        "validation_split_sha256": validation_hash,
        "parameters": parameter_count,
        "completed_optimizer_steps": step,
        "best_cartesian_mse": best if math.isfinite(best) else None,
        "elapsed_seconds": prior_elapsed,
        "checks_without_improvement": checks_without_improvement,
        "history": history,
    })
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    while step < budget and checks_without_improvement < patience:
        target_step = min(budget, ((step // interval) + 1) * interval)
        details = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            epoch=block,
            grad_accum_steps=int(config.get("training.grad_accum_steps")),
            scaler=scaler,
            amp_enabled=amp_enabled,
            grad_clip_norm=float(config.get("training.grad_clip_norm")),
            global_optimizer_step=step,
            max_optimizer_step=target_step,
            return_details=True,
        )
        step = details["global_optimizer_step"]
        block += 1
        if step < target_step:
            continue
        cartesian_mse, _ = validate(
            model, val_loader, metric, device, amp_enabled=amp_enabled
        )
        if not math.isfinite(cartesian_mse):
            raise ValueError(f"{run_id}: nonfinite validation MSE")
        scheduler.step(cartesian_mse)
        if cartesian_mse < best:
            best = cartesian_mse
            checks_without_improvement = 0
            save_best(config.get("training.model_out"), model)
        else:
            checks_without_improvement += 1
        elapsed = prior_elapsed + time.perf_counter() - started
        history.append({
            "step": step,
            "cartesian_mse": cartesian_mse,
            "best_cartesian_mse": best,
            "train_loss": details["loss"],
            "lr": optimizer.param_groups[0]["lr"],
        })
        state = {
            "config_signature": signature,
            "validation_split_sha256": validation_hash,
            "checks_without_improvement": checks_without_improvement,
            "history": history,
            "elapsed_seconds": elapsed,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": (
                torch.cuda.get_rng_state_all() if device.type == "cuda" else []
            ),
            "loader_rng": train_loader.generator.get_state(),
        }
        save_training_checkpoint(
            checkpoint_path, model, optimizer, scheduler, scaler,
            block - 1, best, config, global_optimizer_step=step,
            training_state=state,
        )
        result = {
            "run_id": run_id,
            "status": "running",
            "config_signature": signature,
            "validation_split_sha256": validation_hash,
            "parameters": parameter_count,
            "completed_optimizer_steps": step,
            "best_cartesian_mse": best,
            "elapsed_seconds": elapsed,
            "checks_without_improvement": checks_without_improvement,
            "history": history,
        }
        write_json(result_path, result)
        print(
            f"[{run_id}] step={step}/{budget_label} | mse={cartesian_mse:.9f} | "
            f"best={best:.9f} | lr={optimizer.param_groups[0]['lr']:.7g} | "
            f"no_improvement={checks_without_improvement}/{patience}",
            flush=True,
        )
    # Reconstruct the result from checkpoint state if training was already done.
    result = {
        "run_id": run_id,
        "config_signature": signature,
        "validation_split_sha256": validation_hash,
        "parameters": parameter_count,
        "completed_optimizer_steps": step,
        "best_cartesian_mse": best,
        "elapsed_seconds": prior_elapsed + time.perf_counter() - started,
        "checks_without_improvement": checks_without_improvement,
        "history": history,
        "status": "evaluating",
        "stop_reason": (
            "early_stopping" if checks_without_improvement >= patience
            else "step_cap"
        ),
        "peak_allocated_gb": (
            torch.cuda.max_memory_allocated(device) / 1024**3
            if device.type == "cuda" else 0.0
        ),
    }
    write_json(result_path, result)
    load_model_state(
        model, torch.load(config.get("training.model_out"), map_location=device)
    )
    result["best_checkpoint_metrics"] = evaluate_best(
        model, val_loader, device, output_size, amp_enabled
    )
    result["status"] = "complete"
    write_json(result_path, result)
    print(f"[{run_id}] complete: {json.dumps(result['best_checkpoint_metrics'])}", flush=True)
    del model, optimizer, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def run_comparison(config, only=None, expected_validation_hash=None):
    specifications = config.get("comparison.runs")
    ids = [item["id"] for item in specifications]
    if len(set(ids)) != len(ids) or any(
        not value or os.path.basename(value) != value for value in ids
    ):
        raise ValueError("Run IDs must be unique directory names")
    if only and set(only) - set(ids):
        raise ValueError("Unknown requested run")
    output = config.get("comparison.output_dir")
    results = []
    for specification in specifications:
        if not only or specification["id"] in only:
            train_run(config, specification, expected_validation_hash)
        result = load_result(os.path.join(output, specification["id"], "result.json"))
        if result:
            results.append(result)
        hashes = {item["validation_split_sha256"] for item in results}
        if len(hashes) > 1:
            raise ValueError("Comparison runs used different validation samples")
        write_json(os.path.join(output, "summary.json"), {"results": results})
    fields = [
        "run_id", "status", "parameters", "completed_optimizer_steps",
        "best_cartesian_mse", "elapsed_seconds", "stop_reason",
    ]
    with open(os.path.join(output, "summary.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    run_comparison(get_config(args.config), only=args.only)
