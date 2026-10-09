import argparse
import copy
import json
import math
import os
import time

import optuna
import torch

from config import Config, get_config
from data.dataloader import BASIC_TRANSFORM, ROW_SPLIT_TRANSFORM, get_dataloaders
from models import get_model
from train import (
    TerrainRegressionLoss,
    build_optimizer,
    build_scheduler,
    checkpoint_path_for,
    resume_training,
    save_training_checkpoint,
    train_one_epoch,
    validate,
)
from utils import set_seed


def trial_config(base_config, trial):
    config = Config()
    config.config = copy.deepcopy(base_config.as_dict())
    search = config.get("architecture_search", {}) or {}

    variants = search.get("variants", ["ViT-SMOL", "R50-ViT-B_16"])
    variant = trial.suggest_categorical("variant", variants)
    hidden_sizes = search.get("hidden_sizes", [256, 384, 512])
    hidden_size = trial.suggest_categorical("hidden_size", hidden_sizes)
    compatible_heads = [
        heads
        for heads in search.get("num_heads", [4, 6, 8])
        if all(candidate_size % heads == 0 for candidate_size in hidden_sizes)
    ]
    if not compatible_heads:
        raise ValueError(
            "architecture_search.num_heads must contain at least one value "
            "that divides every configured hidden size"
        )
    num_heads = trial.suggest_categorical("num_heads", compatible_heads)
    num_layers = trial.suggest_int(
        "num_layers",
        int(search.get("min_layers", 4)),
        int(search.get("max_layers", 10)),
        step=int(search.get("layer_step", 2)),
    )
    mlp_ratio = trial.suggest_categorical(
        "mlp_ratio", search.get("mlp_ratios", [2, 3, 4])
    )
    decoder_profile = trial.suggest_categorical(
        "decoder_profile", search.get("decoder_profiles", ["small", "medium"])
    )
    decoder_channels = {
        "small": [192, 96, 48, 24],
        "medium": [256, 128, 64, 32],
        "large": [384, 192, 96, 48],
    }[decoder_profile]

    dropout_rates = search.get("dropout_rates")
    if dropout_rates:
        dropout_rate = trial.suggest_categorical("dropout_rate", dropout_rates)
    else:
        dropout_rate = trial.suggest_float("dropout_rate", 0.0, 0.15, step=0.05)

    params = {
        "variant": variant,
        "img_size": int(search.get("img_size", 256)),
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "mlp_dim": hidden_size * mlp_ratio,
        "dropout_rate": dropout_rate,
        "attention_dropout_rate": 0.0,
        "decoder_channels": decoder_channels,
        "n_skip": 3 if variant.startswith("R50") else 0,
    }
    if not variant.startswith("R50"):
        params["patch_size"] = trial.suggest_categorical(
            "patch_size", search.get("patch_sizes", [16, 32])
        )

    config.set("model.name", "transunet-r50" if variant.startswith("R50") else "transunet")
    config.set("model.params", params)
    config.set("training.lr", trial.suggest_float(
        "lr",
        float(search.get("min_lr", 1e-4)),
        float(search.get("max_lr", 8e-4)),
        log=True,
    ))
    config.set("training.weight_decay", trial.suggest_float(
        "weight_decay",
        float(search.get("min_weight_decay", 1e-6)),
        float(search.get("max_weight_decay", 3e-3)),
        log=True,
    ))
    gradient_weights = search.get("gradient_loss_weights")
    if gradient_weights:
        config.set(
            "training.loss.gradient_weight",
            trial.suggest_categorical("gradient_loss_weight", gradient_weights),
        )
    config.set("training.epochs", int(search.get("epochs_per_trial", 8)))
    config.set("training.early_stopping_patience", 0)
    config.set("training.postprocess_best", False)
    config.set("training.from_scratch", False)
    config.set("data.max_samples", int(search.get("max_samples", 1024)))

    output_dir = search.get("output_dir", "./output/transunet-warmup")
    trial_dir = os.path.join(output_dir, f"trial_{trial.number:04d}")
    config.set("training.model_out", os.path.join(trial_dir, "best.pth"))
    config.set("training.checkpoint_path", os.path.join(trial_dir, "last.pt"))
    return config


def objective(base_config, trial):
    config = trial_config(base_config, trial)
    seed = int(config.get("training.seed", 42)) + trial.number
    set_seed(seed)

    device = torch.device(config.get("training.device", "cuda"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by the warm-up config but is unavailable")

    split_channels = config.get("data.split_channels", False)
    input_dirs = config.get("data.input_dirs")
    multiple_inputs = isinstance(input_dirs, list) and len(input_dirs) > 1
    transform = (
        ROW_SPLIT_TRANSFORM
        if split_channels and not multiple_inputs
        else BASIC_TRANSFORM
    )
    train_loader, val_loader = get_dataloaders(config, transform=transform)

    model = get_model(config).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    trial.set_user_attr("parameters", parameter_count)
    trial.set_user_attr("parameters_millions", parameter_count / 1_000_000)

    train_criterion = TerrainRegressionLoss(
        gradient_weight=config.get("training.loss.gradient_weight", 0.0),
        l1_weight=config.get("training.loss.l1_weight", 0.0),
    )
    val_criterion = torch.nn.MSELoss()
    optimizer = build_optimizer(model, config)
    epochs = int(config.get("training.epochs"))
    scheduler = build_scheduler(optimizer, config, epochs)
    precision = config.get("training.precision", "amp_fp16").lower()
    amp_enabled = device.type == "cuda" and precision in {"amp_fp16", "amp_bf16"}
    amp_dtype = torch.bfloat16 if precision == "amp_bf16" else torch.float16
    scaler = torch.cuda.amp.GradScaler(
        enabled=amp_enabled and amp_dtype == torch.float16
    )

    checkpoint_path = checkpoint_path_for(
        config, config.get("training.model_out")
    )
    start_epoch, best_val_loss, _ = resume_training(
        checkpoint_path,
        None,
        model,
        optimizer,
        scheduler,
        scaler,
        device,
    )

    started_at = time.perf_counter()
    final_val_loss = float("inf")
    try:
        for epoch in range(start_epoch, epochs):
            train_one_epoch(
                model,
                train_loader,
                train_criterion,
                optimizer,
                device,
                epoch=epoch,
                grad_accum_steps=config.get("training.grad_accum_steps", 1),
                scaler=scaler,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
                grad_clip_norm=config.get("training.grad_clip_norm", 1.0),
            )
            final_val_loss, _ = validate(
                model,
                val_loader,
                val_criterion,
                device,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
            )
            scheduler.step()
            best_val_loss = min(best_val_loss, final_val_loss)
            trial.set_user_attr("best_validation_loss", best_val_loss)
            trial.set_user_attr("final_validation_loss", final_val_loss)
            save_training_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                scheduler,
                scaler,
                epoch,
                best_val_loss,
                config,
            )
            trial.report(best_val_loss, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
    except torch.cuda.OutOfMemoryError as error:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise optuna.TrialPruned(f"CUDA out of memory: {error}") from error

    elapsed_seconds = time.perf_counter() - started_at
    trial.set_user_attr("elapsed_seconds", elapsed_seconds)
    trial.set_user_attr("seconds_per_epoch", elapsed_seconds / max(1, epochs - start_epoch))

    cost_weight = float(
        base_config.get("architecture_search.parameter_cost_weight", 0.01)
    )
    return best_val_loss * (
        1.0 + cost_weight * math.log1p(parameter_count / 1_000_000)
    )


def write_best_config(base_config, study):
    best_config = trial_config(base_config, study.best_trial)
    search = best_config.get("architecture_search", {}) or {}
    best_config.config.pop("architecture_search", None)
    best_config.set("data.max_samples", None)
    best_config.set("training.from_scratch", False)
    best_config.set("training.epochs", int(search.get("final_epochs", 150)))
    best_config.set("training.model_out", search.get(
        "final_model_out", "./output/transunet-optimized/best.pth"
    ))
    best_config.set("training.checkpoint_path", search.get(
        "final_checkpoint_path", "./output/transunet-optimized/last.pt"
    ))

    output_path = search.get(
        "best_config_out",
        "./output/transunet-warmup/best_config.json",
    )
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as output_file:
        json.dump(best_config.as_dict(), output_file, indent=2)

    summary_path = os.path.splitext(output_path)[0] + "_summary.json"
    with open(summary_path, "w", encoding="utf-8") as summary_file:
        json.dump(
            {
                "objective": study.best_value,
                "parameters": study.best_trial.params,
                "attributes": study.best_trial.user_attrs,
            },
            summary_file,
            indent=2,
        )
    print(f"Best warm-up configuration written to {output_path}")


def run_search(config):
    search = config.get("architecture_search", {}) or {}
    output_dir = search.get("output_dir", "./output/transunet-warmup")
    os.makedirs(output_dir, exist_ok=True)
    storage_path = os.path.abspath(
        search.get("storage", os.path.join(output_dir, "study.db"))
    )
    storage = f"sqlite:///{storage_path.replace(os.sep, '/')}"
    pruner_name = search.get("pruner", "hyperband").lower()
    if pruner_name == "none":
        pruner = optuna.pruners.NopPruner()
    elif pruner_name == "median":
        pruner = optuna.pruners.MedianPruner(
            n_startup_trials=int(search.get("pruner_startup_trials", 5)),
            n_warmup_steps=int(search.get("pruner_warmup_epochs", 4)),
        )
    elif pruner_name == "hyperband":
        pruner = optuna.pruners.HyperbandPruner(
            min_resource=int(search.get("pruner_warmup_epochs", 2)),
            max_resource=int(search.get("epochs_per_trial", 8)),
            reduction_factor=3,
        )
    else:
        raise ValueError(f"Unsupported architecture_search.pruner: {pruner_name}")

    study = optuna.create_study(
        study_name=search.get("study_name", "transunet-warmup"),
        storage=storage,
        load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(
            seed=config.get("training.seed", 42),
            multivariate=True,
        ),
        pruner=pruner,
    )
    target_trials = int(search.get("n_trials", 20))
    remaining_trials = max(0, target_trials - len(study.trials))
    if remaining_trials > 0:
        study.optimize(
            lambda trial: objective(config, trial),
            n_trials=remaining_trials,
            gc_after_trial=True,
        )
    write_best_config(config, study)
    print("Best trial:", study.best_trial.params)
    return study


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Low-cost TransUNet architecture warm-up search"
    )
    parser.add_argument(
        "-c",
        "--config",
        default="configs/transunet-warmup.json",
        help="Path to warm-up search configuration",
    )
    args = parser.parse_args()
    run_search(get_config(args.config))
