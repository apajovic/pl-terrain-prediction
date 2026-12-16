import argparse
import copy
import csv
import json
import math
import os
import re
import time

import torch

from config import Config, get_config
from data.dataloader import build_transform, get_dataloaders
from models import get_model
from train import (
    TerrainRegressionLoss,
    build_optimizer,
    build_scheduler,
    checkpoint_path_for,
    max_optimizer_steps,
    model_state_dict,
    resume_training,
    save_training_checkpoint,
    scheduler_interval,
    train_one_epoch,
    validate,
)
from utils import set_seed


RUN_CONTROL_KEYS = {
    "id",
    "run_id",
    "model_params",
    "data_params",
    "training_params",
    "resolution",
    "resolutions",
    "radial_resolution",
    "angular_resolution",
    "polar_height",
    "polar_width",
    "seed",
    "seeds",
    "epochs",
    "max_optimizer_steps",
    "max_steps",
    "validation_interval_steps",
    "validation_interval",
    "micro_batch_size",
    "batch_size",
    "gradient_accumulation_steps",
    "grad_accum_steps",
    "effective_batch_size",
    "max_samples",
    "lr",
    "learning_rate",
    "weight_decay",
}


def clone_config(config):
    cloned = Config()
    cloned.config = copy.deepcopy(config.as_dict())
    return cloned


def _slug(value):
    return re.sub(r"[^a-zA-Z0-9_.-]+", "-", str(value)).strip("-")


def _first(mapping, keys, default=None):
    for key in keys:
        if mapping.get(key) is not None:
            return mapping[key]
    return default


def _resolution(value, default_height, default_width):
    if value is None:
        return int(default_height), int(default_width)
    if isinstance(value, dict):
        return (
            int(_first(value, ("radial", "height", "polar_height"))),
            int(_first(value, ("angular", "width", "polar_width"))),
        )
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return int(value[0]), int(value[1])
    if isinstance(value, str):
        parts = re.split(r"[xX,]", value)
        if len(parts) == 2:
            return int(parts[0]), int(parts[1])
    raise ValueError(f"Invalid polar resolution: {value!r}")


def expand_experiment_runs(base_config):
    experiments = base_config.get("module_experiments", {}) or {}
    specifications = experiments.get("runs")
    if specifications is None:
        specifications = experiments.get("combinations", []) or []

    default_height = int(
        _first(
            experiments,
            ("radial_resolution", "polar_height"),
            base_config.get("data.polar_height", 256),
        )
    )
    default_width = int(
        _first(
            experiments,
            ("angular_resolution", "polar_width"),
            base_config.get("data.polar_width", 256),
        )
    )
    default_seed = int(
        experiments.get("seed", base_config.get("training.seed", 42))
    )

    runs = []
    seen_run_ids = set()
    for specification in specifications:
        combination_id = str(specification["id"])
        resolutions = specification.get("resolutions")
        if resolutions is None:
            explicit_resolution = specification.get("resolution")
            if explicit_resolution is None and any(
                specification.get(key) is not None
                for key in (
                    "radial_resolution",
                    "angular_resolution",
                    "polar_height",
                    "polar_width",
                )
            ):
                explicit_resolution = {
                    "radial": _first(
                        specification,
                        ("radial_resolution", "polar_height"),
                        default_height,
                    ),
                    "angular": _first(
                        specification,
                        ("angular_resolution", "polar_width"),
                        default_width,
                    ),
                }
            resolutions = [explicit_resolution]
        seeds = specification.get("seeds")
        if seeds is None:
            seeds = [specification.get("seed", default_seed)]

        for resolution_value in resolutions:
            radial, angular = _resolution(
                resolution_value,
                default_height,
                default_width,
            )
            if radial < 1 or angular < 1:
                raise ValueError("Polar resolutions must be positive")
            for seed_value in seeds:
                seed = int(seed_value)
                run = copy.deepcopy(specification)
                run["combination"] = combination_id
                run["radial_resolution"] = radial
                run["angular_resolution"] = angular
                run["seed"] = seed
                run["run_id"] = (
                    f"{_slug(combination_id)}__r{radial}x{angular}__s{seed}"
                )
                if run["run_id"] in seen_run_ids:
                    raise ValueError(f"Duplicate experiment run: {run['run_id']}")
                seen_run_ids.add(run["run_id"])
                runs.append(run)
    return runs


def combination_config(base_config, run):
    config = clone_config(base_config)
    experiments = config.get("module_experiments", {}) or {}

    model_params = {
        key: value
        for key, value in run.items()
        if key not in RUN_CONTROL_KEYS and key != "combination"
    }
    model_params.update(run.get("model_params", {}) or {})
    for key, value in model_params.items():
        config.set(f"model.params.{key}", value)
    config.set("model.name", "polar-hybrid")

    radial = int(run["radial_resolution"])
    angular = int(run["angular_resolution"])
    config.set("data.polar_height", radial)
    config.set("data.polar_width", angular)
    config.set("data.num_radii", radial)
    config.set("data.num_angles", angular)
    data_params = run.get("data_params", {}) or {}
    for key, value in data_params.items():
        config.set(f"data.{key}", value)
    config.set(
        "data.max_samples",
        _first(run, ("max_samples",), experiments.get("max_samples")),
    )

    seed = int(run["seed"])
    micro_batch = int(
        _first(
            run,
            ("micro_batch_size", "batch_size"),
            experiments.get(
                "micro_batch_size",
                config.get("training.batch_size", 8),
            ),
        )
    )
    accumulation = int(
        _first(
            run,
            ("gradient_accumulation_steps", "grad_accum_steps"),
            experiments.get(
                "gradient_accumulation_steps",
                config.get("training.grad_accum_steps", 1),
            ),
        )
    )
    if micro_batch < 1 or accumulation < 1:
        raise ValueError("Micro-batch and gradient accumulation must be positive")
    effective_batch = int(
        _first(
            run,
            ("effective_batch_size",),
            experiments.get("effective_batch_size", micro_batch * accumulation),
        )
    )
    if effective_batch != micro_batch * accumulation:
        raise ValueError(
            f"{run['run_id']} effective batch {effective_batch} does not equal "
            f"micro-batch {micro_batch} × accumulation {accumulation}"
        )

    config.set("training.seed", seed)
    config.set("training.batch_size", micro_batch)
    config.set("training.grad_accum_steps", accumulation)
    config.set("training.effective_batch_size", effective_batch)
    training_params = run.get("training_params", {}) or {}
    for key, value in training_params.items():
        config.set(f"training.{key}", value)
    learning_rate = _first(run, ("learning_rate", "lr"))
    if learning_rate is not None:
        config.set("training.lr", float(learning_rate))
    if run.get("weight_decay") is not None:
        config.set("training.weight_decay", float(run["weight_decay"]))
    config.set(
        "training.epochs",
        int(
            _first(
                run,
                ("epochs",),
                experiments.get("epochs_per_combination", config.get("training.epochs", 8)),
            )
        ),
    )
    step_budget = _first(
        run,
        ("max_optimizer_steps", "max_steps"),
        experiments.get("max_optimizer_steps"),
    )
    validation_interval = _first(
        run,
        ("validation_interval_steps", "validation_interval"),
        experiments.get("validation_interval_steps"),
    )
    if step_budget is not None:
        config.set("training.max_optimizer_steps", int(step_budget))
        config.set("training.scheduler_interval", "step")
    if validation_interval is not None:
        config.set("training.validation_interval_steps", int(validation_interval))

    config.set("training.selection_metric", "cartesian_mse")
    config.set("training.distillation.weight", 0.0)
    config.set("training.from_scratch", False)
    config.set("training.postprocess_best", False)

    output_dir = experiments.get(
        "output_dir",
        "./output/polar-hybrid-experiments",
    )
    run_dir = os.path.join(output_dir, run["run_id"])
    config.set("training.model_out", os.path.join(run_dir, "best.pth"))
    config.set("training.checkpoint_path", os.path.join(run_dir, "last.pt"))
    return config


def result_path(config):
    return os.path.join(
        os.path.dirname(config.get("training.checkpoint_path")),
        "result.json",
    )


def legacy_result_path(base_config, run):
    experiments = base_config.get("module_experiments", {}) or {}
    if experiments.get("runs") is not None:
        return None
    output_dir = experiments.get(
        "output_dir",
        "./output/polar-hybrid-experiments",
    )
    return os.path.join(output_dir, run["combination"], "result.json")


def load_result(path):
    if not path or not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as result_file:
        return json.load(result_file)


def write_json(path, value):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    temporary_path = f"{path}.tmp"
    with open(temporary_path, "w", encoding="utf-8") as output_file:
        json.dump(value, output_file, indent=2)
    os.replace(temporary_path, path)


SUMMARY_FIELDS = [
    "run_id",
    "combination",
    "status",
    "encoder_type",
    "multiscale_context",
    "global_mixer",
    "mixer_blocks",
    "radial_resolution",
    "angular_resolution",
    "seed",
    "micro_batch_size",
    "gradient_accumulation_steps",
    "effective_batch_size",
    "max_optimizer_steps",
    "validation_interval_steps",
    "completed_epochs",
    "completed_optimizer_steps",
    "parameters",
    "best_cartesian_mse",
    "final_cartesian_mse",
    "final_polar_mse",
    "elapsed_seconds",
    "seconds_per_epoch",
    "seconds_per_optimizer_step",
    "peak_allocated_gb",
    "peak_reserved_gb",
    "error",
]


def write_summary(base_config, results):
    experiments = base_config.get("module_experiments", {}) or {}
    summary_path = experiments.get(
        "summary_out",
        "./output/polar-hybrid-experiments/summary.json",
    )
    ranked = sorted(
        results,
        key=lambda result: (
            result.get("status") != "complete",
            result.get("best_cartesian_mse", float("inf")),
            result.get("run_id", ""),
        ),
    )
    write_json(
        summary_path,
        {
            "selection_metric": "masked_cartesian_mse",
            "results": ranked,
        },
    )

    csv_path = os.path.splitext(summary_path)[0] + ".csv"
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for result in ranked:
            writer.writerow(
                {field: result.get(field) for field in SUMMARY_FIELDS}
            )


def _metadata(run, config):
    return {
        "run_id": run["run_id"],
        "combination": run["combination"],
        "encoder_type": config.get("model.params.encoder_type"),
        "multiscale_context": config.get("model.params.multiscale_context"),
        "global_mixer": config.get("model.params.global_mixer"),
        "mixer_blocks": int(config.get("model.params.mixer_blocks", 1)),
        "radial_resolution": int(config.get("data.polar_height")),
        "angular_resolution": int(config.get("data.polar_width")),
        "seed": int(config.get("training.seed")),
        "micro_batch_size": int(config.get("training.batch_size")),
        "gradient_accumulation_steps": int(
            config.get("training.grad_accum_steps", 1)
        ),
        "effective_batch_size": int(
            config.get("training.effective_batch_size")
        ),
        "max_optimizer_steps": max_optimizer_steps(config),
        "validation_interval_steps": config.get(
            "training.validation_interval_steps"
        ),
    }


def write_best_config(base_config, results, runs):
    completed = [
        result for result in results if result.get("status") == "complete"
    ]
    if not completed:
        return None
    best_result = min(
        completed,
        key=lambda result: result["best_cartesian_mse"],
    )
    run = next(item for item in runs if item["run_id"] == best_result["run_id"])
    config = combination_config(base_config, run)
    experiments = config.get("module_experiments", {}) or {}
    config.config.pop("module_experiments", None)
    config.set("data.max_samples", None)
    training = config.config["training"]
    training.pop("max_optimizer_steps", None)
    training.pop("max_steps", None)
    training.pop("validation_interval_steps", None)
    training["scheduler_interval"] = "epoch"
    config.set("training.epochs", int(experiments.get("final_epochs", 180)))
    config.set(
        "training.model_out",
        experiments.get("final_model_out", "./output/polar-hybrid/best.pth"),
    )
    config.set(
        "training.checkpoint_path",
        experiments.get(
            "final_checkpoint_path",
            "./output/polar-hybrid/last.pt",
        ),
    )
    output_path = experiments.get(
        "best_config_out",
        "./output/polar-hybrid-experiments/best_config.json",
    )
    write_json(output_path, config.as_dict())
    return output_path


def create_criteria(config):
    training = TerrainRegressionLoss(
        polar_weight=config.get("training.loss.polar_weight", 1.0),
        radial_weight=config.get("training.loss.radial_weight", 0.0),
        l1_weight=config.get("training.loss.l1_weight", 0.0),
        gradient_weight=config.get("training.loss.gradient_weight", 0.0),
        cartesian_weight=config.get("training.loss.cartesian_weight", 0.0),
        distillation_weight=0.0,
    )
    cartesian = TerrainRegressionLoss(
        polar_weight=0.0,
        cartesian_weight=1.0,
    )
    polar = torch.nn.MSELoss()
    return training, cartesian, polar


def _validate_metrics(
    model,
    val_loader,
    cartesian_criterion,
    polar_criterion,
    device,
    amp_enabled,
    amp_dtype,
):
    cartesian_mse, _ = validate(
        model,
        val_loader,
        cartesian_criterion,
        device,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
    )
    polar_mse, _ = validate(
        model,
        val_loader,
        polar_criterion,
        device,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
    )
    return cartesian_mse, polar_mse


def completed_requested_budget(result, config):
    if not result or result.get("status") != "complete":
        return False
    step_budget = max_optimizer_steps(config)
    if step_budget is not None:
        return int(result.get("completed_optimizer_steps", 0)) >= step_budget
    return int(result.get("completed_epochs", 0)) >= int(
        config.get("training.epochs", 8)
    )


def run_combination(base_config, run):
    config = combination_config(base_config, run)
    metadata = _metadata(run, config)
    run_id = run["run_id"]
    path = result_path(config)
    existing_result = load_result(path)
    legacy_path = legacy_result_path(base_config, run)
    if existing_result is None:
        existing_result = load_result(legacy_path)
    if completed_requested_budget(existing_result, config):
        existing_result = {**existing_result, **metadata}
        print(f"[{run_id}] already complete; skipping.")
        return existing_result
    if existing_result and existing_result.get("status") == "complete":
        resume_path = config.get("training.checkpoint_path")
        legacy_checkpoint = (
            os.path.join(os.path.dirname(legacy_path), "last.pt")
            if legacy_path
            else None
        )
        if not os.path.isfile(resume_path) and not (
            legacy_checkpoint and os.path.isfile(legacy_checkpoint)
        ):
            raise FileNotFoundError(
                f"Cannot extend completed run {run_id}: checkpoint is missing"
            )

    set_seed(metadata["seed"])
    device = torch.device(config.get("training.device", "cuda"))
    started_at = time.perf_counter()
    prior_elapsed = float((existing_result or {}).get("elapsed_seconds", 0.0))

    try:
        train_loader, val_loader = get_dataloaders(
            config,
            transform=build_transform(config),
        )
        model = get_model(config).to(device)
    except ImportError as error:
        result = {
            **metadata,
            "status": "unavailable",
            "error": str(error),
        }
        write_json(path, result)
        return result

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    train_criterion, cartesian_criterion, polar_criterion = create_criteria(config)
    optimizer = build_optimizer(model, config)
    epochs = int(config.get("training.epochs", 8))
    grad_accum_steps = metadata["gradient_accumulation_steps"]
    optimizer_steps_per_epoch = math.ceil(
        len(train_loader) / grad_accum_steps
    )
    step_budget = metadata["max_optimizer_steps"]
    scheduler = build_scheduler(
        optimizer,
        config,
        epochs,
        total_optimizer_steps=step_budget,
    )
    step_scheduler = scheduler_interval(config) == "step"
    precision = str(config.get("training.precision", "amp_fp16")).lower()
    amp_enabled = device.type == "cuda" and precision in {
        "amp_fp16",
        "amp_bf16",
    }
    amp_dtype = torch.bfloat16 if precision == "amp_bf16" else torch.float16
    scaler = torch.cuda.amp.GradScaler(
        enabled=amp_enabled and amp_dtype == torch.float16
    )
    model_out = config.get("training.model_out")
    checkpoint_path = checkpoint_path_for(config, model_out)
    legacy_checkpoint_path = (
        os.path.join(os.path.dirname(legacy_path), "last.pt")
        if legacy_path
        else None
    )
    (
        start_epoch,
        best_cartesian_mse,
        resumed_path,
        global_optimizer_step,
    ) = resume_training(
        checkpoint_path,
        legacy_checkpoint_path,
        model,
        optimizer,
        scheduler,
        scaler,
        device,
        return_global_step=True,
        optimizer_steps_per_epoch=optimizer_steps_per_epoch,
    )
    prior_budget = (existing_result or {}).get("max_optimizer_steps")
    if (
        resumed_path
        and step_scheduler
        and step_budget is not None
        and prior_budget is not None
        and step_budget > int(prior_budget)
    ):
        # LambdaLR restores its position, but not the new schedule's LR value.
        scheduler.step(global_optimizer_step)
        print(
            f"[{run_id}] extended cosine schedule: "
            f"{prior_budget} -> {step_budget} total updates; "
            f"resumed lr={optimizer.param_groups[0]['lr']:.8g}"
        )
    print(
        f"[{run_id}] parameters={parameter_count:,}; "
        f"start_epoch={start_epoch}; optimizer_step={global_optimizer_step}; "
        f"resume={resumed_path or 'none'}"
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    final_train_loss = None
    final_components = None
    final_cartesian_mse = None
    final_polar_mse = None
    completed_epochs = start_epoch
    validation_interval = int(
        metadata["validation_interval_steps"] or step_budget or 1
    )

    while (
        global_optimizer_step < step_budget
        if step_budget is not None
        else completed_epochs < epochs
    ):
        target_step = (
            min(
                step_budget,
                ((global_optimizer_step // validation_interval) + 1)
                * validation_interval,
            )
            if step_budget is not None
            else None
        )
        train_details = train_one_epoch(
            model,
            train_loader,
            train_criterion,
            optimizer,
            device,
            epoch=completed_epochs,
            grad_accum_steps=grad_accum_steps,
            scaler=scaler,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            grad_clip_norm=float(
                config.get("training.grad_clip_norm", 1.0)
            ),
            teacher_model=None,
            scheduler=scheduler,
            step_scheduler=step_scheduler,
            global_optimizer_step=global_optimizer_step,
            max_optimizer_step=target_step,
            return_details=True,
        )
        final_train_loss = train_details["loss"]
        final_components = train_details["components"]
        global_optimizer_step = train_details["global_optimizer_step"]
        completed_epochs += 1

        should_validate = (
            step_budget is None
            or global_optimizer_step >= target_step
            or global_optimizer_step >= step_budget
        )
        if should_validate:
            final_cartesian_mse, final_polar_mse = _validate_metrics(
                model,
                val_loader,
                cartesian_criterion,
                polar_criterion,
                device,
                amp_enabled,
                amp_dtype,
            )
            if final_cartesian_mse < best_cartesian_mse:
                best_cartesian_mse = final_cartesian_mse
                os.makedirs(os.path.dirname(model_out) or ".", exist_ok=True)
                torch.save(model_state_dict(model), model_out)

        if not step_scheduler:
            scheduler.step()
        save_training_checkpoint(
            checkpoint_path,
            model,
            optimizer,
            scheduler,
            scaler,
            completed_epochs - 1,
            best_cartesian_mse,
            config,
            global_optimizer_step=global_optimizer_step,
        )
        elapsed = prior_elapsed + time.perf_counter() - started_at
        progress = {
            **metadata,
            "status": "running",
            "parameters": parameter_count,
            "completed_epochs": completed_epochs,
            "completed_optimizer_steps": global_optimizer_step,
            "best_cartesian_mse": best_cartesian_mse,
            "final_cartesian_mse": final_cartesian_mse,
            "final_polar_mse": final_polar_mse,
            "final_train_loss": final_train_loss,
            "final_train_components": final_components,
            "elapsed_seconds": elapsed,
            "error": None,
        }
        write_json(path, progress)
        print(
            f"[{run_id}] epoch={completed_epochs} "
            f"optimizer_step={global_optimizer_step}"
            + (
                f" | train={final_train_loss:.6f}"
                if final_train_loss is not None
                else ""
            )
            + (
                f" | cartesian={final_cartesian_mse:.6f}"
                if final_cartesian_mse is not None
                else ""
            )
        )

    if final_cartesian_mse is None:
        final_cartesian_mse, final_polar_mse = _validate_metrics(
            model,
            val_loader,
            cartesian_criterion,
            polar_criterion,
            device,
            amp_enabled,
            amp_dtype,
        )

    elapsed = prior_elapsed + time.perf_counter() - started_at
    result = {
        **metadata,
        "status": "complete",
        "parameters": parameter_count,
        "completed_epochs": completed_epochs,
        "completed_optimizer_steps": global_optimizer_step,
        "best_cartesian_mse": best_cartesian_mse,
        "final_cartesian_mse": final_cartesian_mse,
        "final_polar_mse": final_polar_mse,
        "final_train_loss": final_train_loss,
        "final_train_components": final_components,
        "elapsed_seconds": elapsed,
        "seconds_per_epoch": elapsed / max(1, completed_epochs - start_epoch),
        "seconds_per_optimizer_step": elapsed
        / max(1, global_optimizer_step),
        "peak_allocated_gb": (
            torch.cuda.max_memory_allocated(device) / (1024**3)
            if device.type == "cuda"
            else 0.0
        ),
        "peak_reserved_gb": (
            torch.cuda.max_memory_reserved(device) / (1024**3)
            if device.type == "cuda"
            else 0.0
        ),
        "error": None,
    }
    write_json(path, result)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def run_experiments(config, only=None):
    runs = expand_experiment_runs(config)
    if only:
        requested = set(only)
        selected = [
            run
            for run in runs
            if run["run_id"] in requested or run["combination"] in requested
        ]
        matched = {
            requested_id
            for requested_id in requested
            if any(
                run["run_id"] == requested_id
                or run["combination"] == requested_id
                for run in selected
            )
        }
        missing = requested - matched
        if missing:
            raise ValueError(f"Unknown runs: {', '.join(sorted(missing))}")
        runs_to_execute = selected
    else:
        runs_to_execute = runs

    all_results = []
    for run in runs_to_execute:
        result = run_combination(config, run)
        all_results.append(result)
        write_summary(config, all_results)

    for run in runs:
        run_config = combination_config(config, run)
        result = load_result(result_path(run_config))
        if result is None:
            result = load_result(legacy_result_path(config, run))
            if result is not None:
                result = {**result, **_metadata(run, run_config)}
        if result and not any(
            existing["run_id"] == result["run_id"]
            for existing in all_results
        ):
            all_results.append(result)
    write_summary(config, all_results)
    best_config_path = write_best_config(config, all_results, runs)
    if best_config_path:
        print(f"Best full-training config: {best_config_path}")
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-c",
        "--config",
        default="configs/polar-hybrid-experiments.json",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        help="Run only the named combinations or stable run IDs.",
    )
    args = parser.parse_args()
    run_experiments(get_config(args.config), only=args.only)
