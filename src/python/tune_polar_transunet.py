import argparse
import copy
import json
import os
import time

import optuna
import torch

from config import Config, get_config
from data.dataloader import BASIC_TRANSFORM, get_dataloaders
from models import get_model
from train import (
    TerrainRegressionLoss,
    build_optimizer,
    build_scheduler,
    checkpoint_path_for,
    load_model_state,
    resume_training,
    save_training_checkpoint,
    train_one_epoch,
    validate,
)
from utils import set_seed


DECODER_PROFILES = {
    "tiny": [96, 48, 24, 12],
    "compact": [128, 64, 32, 16],
    "balanced": [160, 80, 40, 20],
    "wide": [192, 96, 48, 24],
}


def trial_config(base_config, trial):
    config = Config()
    config.config = copy.deepcopy(base_config.as_dict())
    search = config.get("architecture_search", {}) or {}

    hidden_size = trial.suggest_categorical(
        "hidden_size", search.get("hidden_sizes", [192, 224])
    )
    mlp_ratio = trial.suggest_categorical(
        "mlp_ratio", search.get("mlp_ratios", [2, 3])
    )
    decoder_profile = trial.suggest_categorical(
        "decoder_profile",
        search.get("decoder_profiles", ["tiny", "compact", "balanced"]),
    )
    model_params = {
        "input_channels": 1,
        "base_channels": trial.suggest_categorical(
            "base_channels", search.get("base_channels", [32, 40])
        ),
        "hidden_size": hidden_size,
        "num_layers": trial.suggest_categorical(
            "num_layers", search.get("num_layers", [6, 8])
        ),
        "num_heads": trial.suggest_categorical(
            "num_heads", search.get("num_heads", [4])
        ),
        "mlp_dim": hidden_size * mlp_ratio,
        "patch_size": trial.suggest_categorical(
            "patch_size", search.get("patch_sizes", [4, 8])
        ),
        "dropout_rate": trial.suggest_categorical(
            "dropout_rate", search.get("dropout_rates", [0.05, 0.1])
        ),
        "decoder_channels": DECODER_PROFILES[decoder_profile],
        "gradient_checkpointing": False,
    }
    config.set("model.name", "polar-transunet")
    config.set("model.params", model_params)
    config.set(
        "training.lr",
        trial.suggest_float(
            "lr",
            float(search.get("min_lr", 2e-4)),
            float(search.get("max_lr", 8e-4)),
            log=True,
        ),
    )
    config.set(
        "training.weight_decay",
        trial.suggest_float(
            "weight_decay",
            float(search.get("min_weight_decay", 1e-5)),
            float(search.get("max_weight_decay", 3e-4)),
            log=True,
        ),
    )
    config.set(
        "training.loss.radial_weight",
        trial.suggest_categorical(
            "radial_weight", search.get("radial_weights", [0.5, 1.0])
        ),
    )
    config.set(
        "training.loss.cartesian_weight",
        trial.suggest_categorical(
            "cartesian_weight", search.get("cartesian_weights", [0.5, 1.0, 2.0])
        ),
    )
    config.set(
        "training.loss.gradient_weight",
        trial.suggest_categorical(
            "gradient_weight", search.get("gradient_weights", [0.02, 0.05])
        ),
    )
    config.set("training.epochs", int(search.get("epochs_per_trial", 8)))
    config.set("training.from_scratch", False)
    config.set("training.postprocess_best", False)
    config.set("training.selection_metric", "cartesian_mse")
    config.set("data.max_samples", int(search.get("max_samples", 1024)))

    output_dir = search.get("output_dir", "./output/polar-transunet-search")
    trial_dir = os.path.join(output_dir, f"trial_{trial.number:04d}")
    config.set("training.model_out", os.path.join(trial_dir, "best.pth"))
    config.set("training.checkpoint_path", os.path.join(trial_dir, "last.pt"))
    return config


def load_teacher(config, device):
    weight = float(config.get("training.distillation.weight", 0.0))
    if weight <= 0:
        return None
    teacher_config = get_config(config.get("training.distillation.config"))
    teacher = get_model(teacher_config).to(device)
    load_model_state(
        teacher,
        torch.load(
            config.get("training.distillation.checkpoint"),
            map_location=device,
        ),
    )
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    return teacher


def objective(base_config, trial):
    config = trial_config(base_config, trial)
    set_seed(int(config.get("training.seed", 42)) + trial.number)
    device = torch.device(config.get("training.device", "cuda"))

    train_loader, val_loader = get_dataloaders(
        config,
        transform=BASIC_TRANSFORM,
    )
    model = get_model(config).to(device)
    teacher = load_teacher(config, device)
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trial.set_user_attr("parameters", parameter_count)
    trial.set_user_attr("parameters_millions", parameter_count / 1_000_000)

    train_criterion = TerrainRegressionLoss(
        polar_weight=config.get("training.loss.polar_weight", 1.0),
        radial_weight=config.get("training.loss.radial_weight", 1.0),
        l1_weight=config.get("training.loss.l1_weight", 0.0),
        gradient_weight=config.get("training.loss.gradient_weight", 0.0),
        cartesian_weight=config.get("training.loss.cartesian_weight", 1.0),
        distillation_weight=config.get("training.distillation.weight", 0.0),
    )
    validation_criterion = TerrainRegressionLoss(
        polar_weight=0.0,
        cartesian_weight=1.0,
    )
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
            teacher_model=teacher,
        )
        val_loss, _ = validate(
            model,
            val_loader,
            validation_criterion,
            device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
        )
        scheduler.step()
        best_val_loss = min(best_val_loss, val_loss)
        trial.set_user_attr("best_cartesian_mse", best_val_loss)
        trial.set_user_attr("final_cartesian_mse", val_loss)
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

    elapsed = time.perf_counter() - started_at
    trial.set_user_attr("elapsed_seconds", elapsed)
    trial.set_user_attr("seconds_per_epoch", elapsed / max(1, epochs - start_epoch))
    return best_val_loss


def write_best_config(base_config, study):
    best_config = trial_config(base_config, study.best_trial)
    search = best_config.get("architecture_search", {}) or {}
    best_config.config.pop("architecture_search", None)
    best_config.set("data.max_samples", None)
    best_config.set("training.from_scratch", False)
    best_config.set("training.epochs", int(search.get("final_epochs", 180)))
    best_config.set(
        "training.model_out",
        search.get(
            "final_model_out",
            "./output/polar-transunet/best.pth",
        ),
    )
    best_config.set(
        "training.checkpoint_path",
        search.get(
            "final_checkpoint_path",
            "./output/polar-transunet/last.pt",
        ),
    )
    output_path = search.get(
        "best_config_out",
        "./output/polar-transunet-search/best_config.json",
    )
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as output_file:
        json.dump(best_config.as_dict(), output_file, indent=2)
    with open(
        os.path.splitext(output_path)[0] + "_summary.json",
        "w",
        encoding="utf-8",
    ) as summary_file:
        json.dump(
            {
                "objective": study.best_value,
                "parameters": study.best_trial.params,
                "attributes": study.best_trial.user_attrs,
            },
            summary_file,
            indent=2,
        )


def run_search(config):
    search = config.get("architecture_search", {}) or {}
    output_dir = search.get("output_dir", "./output/polar-transunet-search")
    os.makedirs(output_dir, exist_ok=True)
    storage_path = os.path.abspath(
        search.get("storage", os.path.join(output_dir, "study.db"))
    )
    storage = f"sqlite:///{storage_path.replace(os.sep, '/')}"
    study = optuna.create_study(
        study_name=search.get("study_name", "polar-transunet-search"),
        storage=storage,
        load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(
            seed=config.get("training.seed", 42),
            multivariate=True,
        ),
        pruner=optuna.pruners.NopPruner(),
    )
    target_trials = int(search.get("n_trials", 12))
    remaining_trials = max(0, target_trials - len(study.trials))
    if remaining_trials:
        study.optimize(
            lambda trial: objective(config, trial),
            n_trials=remaining_trials,
            gc_after_trial=True,
        )
    write_best_config(config, study)
    print("Best trial:", study.best_trial.params)
    return study


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-c",
        "--config",
        default="configs/polar-transunet-search.json",
    )
    args = parser.parse_args()
    run_search(get_config(args.config))
