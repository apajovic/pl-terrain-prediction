# train.py
# Main training script (configurable, supports Optuna, local/AML)
import os
import math
from contextlib import nullcontext
import torch
import torch.distributed as dist
import torch.nn.functional as F
import mlflow

from data.dataloader import build_transform, get_dataloaders, get_tensor_sizes
from ddp_utils import (
    initialize_ddp,
    cleanup_ddp,
    get_rank,
    get_local_rank,
    get_world_size,
    is_main_process,
    is_distributed_training,
    synchronize,
    reduce_tensor,
)
import matplotlib.pyplot as plt
from config import get_config
from utils import set_seed
from preprocess import unwrap_img
from postprocess import wrap_img
from metrics import rmse_to_dB
from models import get_model
from polar_geometry import DifferentiablePolarToCartesian
import numpy as np
import time


def configure_mlflow(config):
    tracking_uri = config.get("mlflow.tracking_uri") or os.environ.get(
        "MLFLOW_TRACKING_URI"
    )
    if not tracking_uri:
        database_path = os.path.abspath(
            config.get("mlflow.database_path", "./output/mlflow.db")
        )
        os.makedirs(os.path.dirname(database_path) or ".", exist_ok=True)
        tracking_uri = f"sqlite:///{database_path.replace(os.sep, '/')}"

    mlflow.set_tracking_uri(tracking_uri)
    experiment_name = config.get("mlflow.experiment_name")
    if experiment_name:
        mlflow.set_experiment(experiment_name)
    return tracking_uri


class TerrainRegressionLoss(torch.nn.Module):
    def __init__(
        self,
        gradient_weight=0.0,
        l1_weight=0.0,
        polar_weight=1.0,
        radial_weight=0.0,
        cartesian_weight=0.0,
        distillation_weight=0.0,
        cartesian_output_size=(256, 256),
    ):
        super().__init__()
        self.gradient_weight = float(gradient_weight)
        self.l1_weight = float(l1_weight)
        self.polar_weight = float(polar_weight)
        self.radial_weight = float(radial_weight)
        self.cartesian_weight = float(cartesian_weight)
        self.distillation_weight = float(distillation_weight)
        self.polar_to_cartesian = (
            DifferentiablePolarToCartesian(output_size=cartesian_output_size)
            if self.cartesian_weight > 0
            else None
        )

    @staticmethod
    def _masked_mse(outputs, targets, mask):
        mask = mask.to(dtype=outputs.dtype)
        squared_error = (outputs - targets).square() * mask
        return squared_error.sum() / mask.sum().clamp_min(1.0)

    def _polar_mse(self, outputs, targets):
        if self.radial_weight <= 0:
            return F.mse_loss(outputs, targets)
        height = outputs.shape[-2]
        weights = torch.linspace(
            0.5 / height,
            1.0,
            height,
            device=outputs.device,
            dtype=outputs.dtype,
        )
        weights = weights / weights.mean()
        weights = weights.view(1, 1, height, 1)
        radial_mse = ((outputs - targets).square() * weights).mean()
        regular_mse = F.mse_loss(outputs, targets)
        return (
            self.radial_weight * radial_mse
            + (1.0 - self.radial_weight) * regular_mse
        )

    def compute_components(
        self,
        outputs,
        targets,
        cartesian_targets=None,
        cartesian_valid_mask=None,
        teacher_outputs=None,
    ):
        components = {}
        loss = outputs.new_zeros(())
        if self.polar_weight > 0:
            polar_mse = self._polar_mse(outputs, targets)
            components["polar_mse"] = polar_mse
            loss = loss + self.polar_weight * polar_mse
        if self.l1_weight > 0 and self.polar_weight > 0:
            polar_l1 = F.l1_loss(outputs, targets)
            components["polar_l1"] = polar_l1
            loss = loss + self.l1_weight * polar_l1
        if self.gradient_weight > 0 and self.polar_weight > 0:
            output_dx = outputs[..., :, 1:] - outputs[..., :, :-1]
            target_dx = targets[..., :, 1:] - targets[..., :, :-1]
            output_seam = outputs[..., :, :1] - outputs[..., :, -1:]
            target_seam = targets[..., :, :1] - targets[..., :, -1:]
            output_dy = outputs[..., 1:, :] - outputs[..., :-1, :]
            target_dy = targets[..., 1:, :] - targets[..., :-1, :]
            gradient_loss = (
                F.l1_loss(output_dx, target_dx)
                + F.l1_loss(output_seam, target_seam)
                + F.l1_loss(output_dy, target_dy)
            )
            components["gradient"] = gradient_loss
            loss = loss + self.gradient_weight * gradient_loss
        if self.cartesian_weight > 0:
            if cartesian_targets is None or cartesian_valid_mask is None:
                raise ValueError(
                    "Cartesian targets and masks are required when cartesian_weight > 0"
                )
            wrapped_outputs = self.polar_to_cartesian(outputs)
            valid_mask = (
                cartesian_valid_mask
                * self.polar_to_cartesian.circle_mask.to(
                    device=outputs.device,
                    dtype=outputs.dtype,
                )
            )
            cartesian_loss = self._masked_mse(
                wrapped_outputs,
                cartesian_targets,
                valid_mask,
            )
            components["cartesian_mse"] = cartesian_loss
            loss = loss + self.cartesian_weight * cartesian_loss
        if self.distillation_weight > 0:
            if teacher_outputs is None:
                raise ValueError(
                    "Teacher outputs are required when distillation_weight > 0"
                )
            distillation_mse = F.mse_loss(
                outputs, teacher_outputs
            )
            components["distillation_mse"] = distillation_mse
            loss = loss + self.distillation_weight * distillation_mse
        components["total"] = loss
        return components

    def forward(
        self,
        outputs,
        targets,
        cartesian_targets=None,
        cartesian_valid_mask=None,
        teacher_outputs=None,
        return_components=False,
    ):
        components = self.compute_components(
            outputs,
            targets,
            cartesian_targets,
            cartesian_valid_mask,
            teacher_outputs,
        )
        if return_components:
            return components
        return components["total"]


def unpack_batch(batch):
    if len(batch) == 2:
        inputs, targets = batch
        return inputs, targets, None, None
    if len(batch) == 4:
        return batch
    raise ValueError(f"Expected a 2- or 4-item batch, got {len(batch)}")


def compute_loss(
    criterion,
    outputs,
    targets,
    cartesian_targets=None,
    cartesian_valid_mask=None,
    teacher_outputs=None,
    return_components=False,
):
    if isinstance(criterion, TerrainRegressionLoss):
        return criterion(
            outputs,
            targets,
            cartesian_targets,
            cartesian_valid_mask,
            teacher_outputs,
            return_components=return_components,
        )
    loss = criterion(outputs, targets)
    if return_components:
        return {"total": loss}
    return loss


def build_optimizer(model, config):
    optimizer_type = config.get("training.optimizer", "adamw").lower()
    optimizer_kwargs = {
        "lr": config.get("training.lr", 3e-4),
        "weight_decay": config.get("training.weight_decay", 1e-4),
    }
    if optimizer_type == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            betas=tuple(config.get("training.betas", [0.9, 0.999])),
            **optimizer_kwargs,
        )
    if optimizer_type == "adam":
        optimizer_kwargs.pop("weight_decay")
        return torch.optim.Adam(model.parameters(), **optimizer_kwargs)
    raise ValueError(f"Unsupported optimizer: {optimizer_type}")


def scheduler_interval(config):
    configured_interval = config.get("training.scheduler_interval")
    if configured_interval:
        interval = str(configured_interval).lower()
    elif (
        config.get("training.warmup_steps") is not None
        or config.get("training.max_optimizer_steps") is not None
        or config.get("training.max_steps") is not None
    ):
        interval = "step"
    else:
        interval = "epoch"
    if interval not in {"epoch", "step"}:
        raise ValueError("training.scheduler_interval must be 'epoch' or 'step'")
    return interval


def max_optimizer_steps(config):
    value = config.get("training.max_optimizer_steps")
    if value is None:
        value = config.get("training.max_steps")
    if value is None:
        return None
    value = int(value)
    return value if value > 0 else None


def build_scheduler(optimizer, config, num_epochs, total_optimizer_steps=None):
    scheduler_type = config.get("training.scheduler", "warmup_cosine").lower()
    interval = scheduler_interval(config)
    if scheduler_type == "step":
        if interval != "epoch":
            raise ValueError("StepLR only supports epoch scheduler intervals")
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=config.get("training.lr_step", 80),
            gamma=config.get("training.lr_gamma", 0.1),
        )
    if scheduler_type != "warmup_cosine":
        raise ValueError(f"Unsupported scheduler: {scheduler_type}")

    min_lr_ratio = float(config.get("training.min_lr_ratio", 0.03))
    if interval == "step":
        if total_optimizer_steps is None or int(total_optimizer_steps) < 1:
            raise ValueError(
                "Step-based warmup/cosine scheduling requires total_optimizer_steps"
            )
        schedule_length = int(total_optimizer_steps)
        warmup_length = min(
            int(config.get("training.warmup_steps", 0)),
            max(0, schedule_length - 1),
        )
    else:
        schedule_length = int(num_epochs)
        warmup_length = min(
            int(config.get("training.warmup_epochs", 5)),
            max(0, schedule_length - 1),
        )

    def lr_lambda(position):
        if warmup_length > 0 and position < warmup_length:
            return max(min_lr_ratio, float(position + 1) / warmup_length)
        progress = (position - warmup_length) / max(
            1, schedule_length - warmup_length - 1
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def checkpoint_path_for(config, model_path):
    configured_path = config.get("training.checkpoint_path")
    if configured_path:
        return configured_path
    stem, _ = os.path.splitext(model_path)
    return f"{stem}.last.pt"


def autocast_context(device, enabled, dtype):
    if not enabled:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def model_state_dict(model):
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        model = model.module
    return model.state_dict()


def load_model_state(model, state_dict):
    target_model = (
        model.module
        if isinstance(model, torch.nn.parallel.DistributedDataParallel)
        else model
    )
    try:
        target_model.load_state_dict(state_dict)
    except RuntimeError:
        stripped_state = {
            key.removeprefix("module."): value for key, value in state_dict.items()
        }
        target_model.load_state_dict(stripped_state)


def save_training_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    scaler,
    epoch,
    best_val_loss,
    config,
    global_optimizer_step=None,
    training_state=None,
):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    checkpoint = {
        "format_version": 3,
        "epoch": epoch,
        "model_state": model_state_dict(model),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "scaler_state": scaler.state_dict(),
        "best_val_loss": best_val_loss,
        "config": config.as_dict(),
    }
    if global_optimizer_step is not None:
        checkpoint["global_optimizer_step"] = int(global_optimizer_step)
    if training_state is not None:
        checkpoint["training_state"] = training_state
    temporary_path = f"{path}.tmp"
    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, path)


def resume_training(
    checkpoint_path,
    legacy_model_path,
    model,
    optimizer,
    scheduler,
    scaler,
    device,
    return_global_step=False,
    optimizer_steps_per_epoch=0,
    return_training_state=False,
):
    path = checkpoint_path if os.path.exists(checkpoint_path) else legacy_model_path
    if not path or not os.path.exists(path):
        result = (0, float("inf"), None, 0)
        if return_training_state:
            return (*result, {})
        return result if return_global_step else result[:3]

    checkpoint = torch.load(path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        load_model_state(model, checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        if checkpoint.get("scaler_state"):
            scaler.load_state_dict(checkpoint["scaler_state"])
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        global_optimizer_step = int(
            checkpoint.get(
                "global_optimizer_step",
                start_epoch * int(optimizer_steps_per_epoch),
            )
        )
        result = (
            start_epoch,
            float(checkpoint.get("best_val_loss", float("inf"))),
            path,
            global_optimizer_step,
        )
        if return_training_state:
            return (*result, checkpoint.get("training_state", {}))
        return result if return_global_step else result[:3]

    load_model_state(model, checkpoint)
    result = (0, float("inf"), path, 0)
    if return_training_state:
        return (*result, {})
    return result if return_global_step else result[:3]


def preprocess_data(config):
    polar_size = (
        int(config.get("data.polar_height", config.get("data.num_radii", 256))),
        int(config.get("data.polar_width", config.get("data.num_angles", 256))),
    )
    unwrap_img(
        config.get("data.wrap_dir"),
        config.get("data.unwrap_dir"),
        polar_size[1],
        polar_size[0],
        polar_size,
        config.get("data.make_static", False),
        config.get(
            "data.base_img_path",
            "data/base/out_unwrapped/no_obstacle_unwrapped.png",
        ),
        n_jobs=int(config.get("data.preprocess_jobs", -1)),
        method=config.get("data.unwrap_method", "nearest"),
        overwrite=bool(config.get("data.overwrite_preprocessed", False)),
    )


def postprocess_and_plot(pred_tensor, config, save_dir=None, show=True):
    pred_np = pred_tensor.detach().cpu().numpy().squeeze(1)
    wrap_dir = save_dir or config.get("output.wrap_pred_dir", "./wrap_pred")
    os.makedirs(wrap_dir, exist_ok=True)
    wrapped = wrap_img(
        wrap_dir,
        pred_np,
        (256, 256),
        config.get("data.base_name", "PL_pred"),
        is_tensor=True,
    )
    for i in range(min(4, wrapped.shape[-1])):
        plt.imshow(wrapped[:, :, i], cmap="gray")
        plt.title(f"Postprocessed {i+1}")
        if save_dir:
            plt.savefig(os.path.join(wrap_dir, f"postprocessed_{i+1}.png"))
            mlflow.log_artifact(
                os.path.join(wrap_dir, f"postprocessed_{i+1}.png"),
                artifact_path="output_images",
            )
        if show:
            plt.show()
        plt.close()
    return wrapped


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    epoch=0,
    grad_accum_steps=1,
    scaler=None,
    amp_enabled=False,
    amp_dtype=torch.float16,
    grad_clip_norm=0.0,
    teacher_model=None,
    scheduler=None,
    step_scheduler=False,
    global_optimizer_step=0,
    max_optimizer_step=None,
    return_details=False,
):
    model.train()
    running_loss = torch.zeros((), dtype=torch.float64, device=device)
    processed_batches = 0
    component_sums = {}
    component_samples = 0
    stopped_at_step_budget = False

    # Set epoch for DistributedSampler to ensure proper shuffling across ranks
    if hasattr(loader, "sampler") and hasattr(loader.sampler, "set_epoch"):
        loader.sampler.set_epoch(epoch)

    # Context manager to skip gradient sync during accumulation steps.
    # When using DDP, backward() triggers an all-reduce by default.
    # model.no_sync() suppresses that so we only sync on the final micro-step.
    ddp_model = model  # might be DDP-wrapped or plain
    use_no_sync = isinstance(model, torch.nn.parallel.DistributedDataParallel) and grad_accum_steps > 1

    optimizer.zero_grad(set_to_none=True)
    for step_idx, batch in enumerate(loader):
        inputs, targets, cartesian_targets, cartesian_valid_mask = unpack_batch(batch)
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        if cartesian_targets is not None:
            cartesian_targets = cartesian_targets.to(device, non_blocking=True)
            cartesian_valid_mask = cartesian_valid_mask.to(device, non_blocking=True)

        # Determine whether this is an accumulation step (skip allreduce) or sync step
        is_sync_step = (step_idx + 1) % grad_accum_steps == 0 or (step_idx + 1) == len(loader)

        if use_no_sync and not is_sync_step:
            ctx = ddp_model.no_sync()
        else:
            ctx = nullcontext()

        with ctx:
            with autocast_context(device, amp_enabled, amp_dtype):
                outputs = model(inputs)
                teacher_outputs = None
                if teacher_model is not None:
                    with torch.no_grad():
                        teacher_outputs = teacher_model(inputs)
                loss_components = compute_loss(
                    criterion,
                    outputs,
                    targets,
                    cartesian_targets,
                    cartesian_valid_mask,
                    teacher_outputs,
                    return_components=True,
                )
                loss = loss_components["total"]
                scaled_loss = loss / grad_accum_steps
            if scaler is not None and scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

        running_loss.add_(loss.detach())
        processed_batches += 1
        batch_size = inputs.shape[0]
        component_samples += batch_size
        if return_details:
            for name, value in loss_components.items():
                if name not in component_sums:
                    component_sums[name] = torch.zeros(
                        (), dtype=torch.float64, device=device
                    )
                component_sums[name].add_(value.detach(), alpha=batch_size)

        if is_sync_step:
            optimizer_step_performed = True
            if scaler is not None and scaler.is_enabled():
                scale_before_step = scaler.get_scale()
                if grad_clip_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer_step_performed = scaler.get_scale() >= scale_before_step
            else:
                if grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if optimizer_step_performed:
                global_optimizer_step += 1
                if step_scheduler and scheduler is not None:
                    scheduler.step()
            if (
                max_optimizer_step is not None
                and global_optimizer_step >= max_optimizer_step
            ):
                stopped_at_step_budget = True
                break

    # Synchronize loss across all processes (scalar only)
    avg_loss_tensor = running_loss / max(1, processed_batches)
    if is_distributed_training():
        dist.all_reduce(avg_loss_tensor, op=dist.ReduceOp.SUM)
        avg_loss_tensor /= get_world_size()
    avg_loss = avg_loss_tensor.item()

    if return_details:
        component_means = {}
        if component_sums:
            names = sorted(component_sums)
            values = torch.stack([component_sums[name] for name in names])
            values /= max(1, component_samples)
            if is_distributed_training():
                dist.all_reduce(values, op=dist.ReduceOp.SUM)
                values /= get_world_size()
            component_means = dict(zip(names, values.cpu().tolist()))
        return {
            "loss": avg_loss,
            "components": component_means,
            "global_optimizer_step": global_optimizer_step,
            "stopped_at_step_budget": stopped_at_step_budget,
        }
    return avg_loss


def validate(
    model,
    loader,
    criterion,
    device,
    amp_enabled=False,
    amp_dtype=torch.float16,
    collect_predictions=False,
):
    model.eval()
    val_loss = torch.zeros((), dtype=torch.float64, device=device)
    processed_batches = 0
    cartesian_squared_error_sum = torch.zeros(
        (), dtype=torch.float64, device=device
    )
    cartesian_valid_count = torch.zeros(
        (), dtype=torch.float64, device=device
    )
    exact_cartesian_metric = (
        isinstance(criterion, TerrainRegressionLoss)
        and criterion.cartesian_weight > 0
        and criterion.polar_weight == 0
        and criterion.l1_weight == 0
        and criterion.gradient_weight == 0
        and criterion.distillation_weight == 0
    )
    preds = []
    with torch.no_grad():
        for batch in loader:
            inputs, targets, cartesian_targets, cartesian_valid_mask = unpack_batch(
                batch
            )
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if cartesian_targets is not None:
                cartesian_targets = cartesian_targets.to(device, non_blocking=True)
                cartesian_valid_mask = cartesian_valid_mask.to(
                    device, non_blocking=True
                )
            with autocast_context(device, amp_enabled, amp_dtype):
                outputs = model(inputs)
                if not exact_cartesian_metric:
                    val_loss.add_(
                        compute_loss(
                            criterion,
                            outputs,
                            targets,
                            cartesian_targets,
                            cartesian_valid_mask,
                        ).detach()
                    )
            processed_batches += 1
            if exact_cartesian_metric:
                if cartesian_targets is None or cartesian_valid_mask is None:
                    raise ValueError(
                        "Cartesian targets and masks are required when cartesian_weight > 0"
                    )
                wrapped_outputs = criterion.polar_to_cartesian(outputs)
                valid_mask = (
                    cartesian_valid_mask.to(dtype=outputs.dtype)
                    * criterion.polar_to_cartesian.circle_mask.to(
                        device=outputs.device,
                        dtype=outputs.dtype,
                    )
                )
                cartesian_squared_error_sum += (
                    (wrapped_outputs - cartesian_targets).square()
                    * valid_mask
                ).double().sum()
                cartesian_valid_count += valid_mask.double().sum()
            if collect_predictions:
                preds.append(outputs.detach().cpu())

    preds = torch.cat(preds, dim=0) if preds else None

    if exact_cartesian_metric:
        totals = torch.stack(
            [cartesian_squared_error_sum, cartesian_valid_count]
        )
        if is_distributed_training():
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        avg_loss = (
            totals[0] / totals[1].clamp_min(1.0)
        ).item() * criterion.cartesian_weight
    else:
        # Generic criteria retain the historical mean-of-batch-loss behavior.
        avg_loss_tensor = val_loss / max(1, processed_batches)
        if is_distributed_training():
            dist.all_reduce(avg_loss_tensor, op=dist.ReduceOp.SUM)
            avg_loss_tensor /= get_world_size()
        avg_loss = avg_loss_tensor.item()

    return avg_loss, preds


def main(config):
    # ── DDP init ──────────────────────────────────────────────────────
    if dist.is_available() and int(os.environ.get("WORLD_SIZE", 1)) > 1:
        initialize_ddp(config.get("training.ddp.backend", "nccl"))

    if is_main_process():
        print("Loaded config:", config.as_dict())

    set_seed(config.get("training.seed", 42))

    # ── Device ────────────────────────────────────────────────────────
    if is_distributed_training():
        local_rank = get_local_rank()
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device(config.get("training.device", "cpu"))
    config.set("device", str(device))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = config.get("training.allow_tf32", True)
        torch.backends.cudnn.allow_tf32 = config.get("training.allow_tf32", True)
        torch.backends.cudnn.benchmark = config.get("training.cudnn_benchmark", True)
        torch.set_float32_matmul_precision("high")

    # ── Preprocessing (rank 0 only) ──────────────────────────────────
    if is_main_process():
        if not config.get("data", {}).get("skip_preprocess", False):
            print("Starting preprocessing...")
            preprocess_data(config)
            print("Preprocessing done.")
        else:
            print("Skipping preprocessing.")
    if is_distributed_training():
        synchronize()

    # ── Data loaders ─────────────────────────────────────────────────
    transform = build_transform(config)
    polar_size, cartesian_size = get_tensor_sizes(config)

    train_loader, val_loader = get_dataloaders(
        config, transform=transform, use_ddp=is_distributed_training()
    )
    if is_main_process():
        print("Data loaders ready.")

    # ── Model ────────────────────────────────────────────────────────
    model = get_model(config).to(device)
    distillation_weight = float(
        config.get("training.distillation.weight", 0.0)
    )
    teacher_model = None
    if distillation_weight > 0:
        teacher_config_path = config.get("training.distillation.config")
        teacher_checkpoint_path = config.get("training.distillation.checkpoint")
        if not teacher_config_path or not teacher_checkpoint_path:
            raise ValueError(
                "Distillation requires training.distillation.config and checkpoint"
            )
        teacher_config = get_config(teacher_config_path)
        teacher_model = get_model(teacher_config).to(device)
        load_model_state(
            teacher_model,
            torch.load(teacher_checkpoint_path, map_location=device),
        )
        teacher_model.eval()
        for parameter in teacher_model.parameters():
            parameter.requires_grad_(False)
        if is_main_process():
            print(f"Loaded distillation teacher from {teacher_checkpoint_path}")

    if is_distributed_training():
        if is_main_process():
            print(f"Using {get_world_size()} GPUs for distributed training")
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=config.get("training.ddp.find_unused_parameters", False),
        )
    else:
        if is_main_process():
            print("Using single GPU/CPU")

    if is_main_process():
        print(f"Model '{config.get('model.name', 'unet')}' initialized.")

    # ── Optimiser / scheduler / checkpoint ───────────────────────────
    model_path = config.get("training.model_out", "./best_model.pth")
    checkpoint_path = checkpoint_path_for(config, model_path)
    num_epochs = int(config.get("training.epochs", 150))
    grad_accum_steps = int(
        os.environ.get(
            "GRAD_ACCUM_STEPS",
            config.get("training.grad_accum_steps", 1),
        )
    )
    optimizer_steps_per_epoch = math.ceil(len(train_loader) / grad_accum_steps)
    optimizer_step_budget = max_optimizer_steps(config)
    total_optimizer_steps = (
        optimizer_step_budget
        if optimizer_step_budget is not None
        else num_epochs * optimizer_steps_per_epoch
    )
    step_scheduler = scheduler_interval(config) == "step"
    train_criterion = TerrainRegressionLoss(
        gradient_weight=config.get("training.loss.gradient_weight", 0.0),
        l1_weight=config.get("training.loss.l1_weight", 0.0),
        polar_weight=config.get("training.loss.polar_weight", 1.0),
        radial_weight=config.get("training.loss.radial_weight", 0.0),
        cartesian_weight=config.get("training.loss.cartesian_weight", 0.0),
        distillation_weight=distillation_weight,
        cartesian_output_size=cartesian_size,
    )
    if config.get("training.selection_metric", "polar_mse") == "cartesian_mse":
        val_criterion = TerrainRegressionLoss(
            polar_weight=0.0,
            cartesian_weight=1.0,
            cartesian_output_size=cartesian_size,
        )
    else:
        val_criterion = torch.nn.MSELoss()
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(
        optimizer,
        config,
        num_epochs,
        total_optimizer_steps=total_optimizer_steps,
    )

    precision = config.get("training.precision", "amp_fp16").lower()
    amp_enabled = device.type == "cuda" and precision in {"amp_fp16", "amp_bf16"}
    amp_dtype = torch.bfloat16 if precision == "amp_bf16" else torch.float16
    scaler = torch.cuda.amp.GradScaler(
        enabled=amp_enabled and amp_dtype == torch.float16
    )

    start_epoch = 0
    global_optimizer_step = 0
    best_val_loss = float("inf")
    if not config.get("training.from_scratch", False):
        start_epoch, best_val_loss, resumed_path, global_optimizer_step = resume_training(
            checkpoint_path,
            model_path,
            model,
            optimizer,
            scheduler,
            scaler,
            device,
            return_global_step=True,
            optimizer_steps_per_epoch=optimizer_steps_per_epoch,
        )
        if is_main_process():
            if resumed_path:
                print(
                    f"Resumed from {resumed_path} at epoch {start_epoch + 1}; "
                    f"optimizer step={global_optimizer_step}; "
                    f"best val loss={best_val_loss:.6f}"
                )
            else:
                print("No checkpoint found; training from scratch.")
    elif is_main_process():
        print("Training from scratch (--from_scratch).")

    # ── MLflow (rank 0 only) ─────────────────────────────────────────
    if is_main_process():
        tracking_uri = configure_mlflow(config)
        print(f"MLflow tracking URI: {tracking_uri}")
        mlflow.start_run(
            run_name=f"train-{config.get('model.name')}-{int(time.time())}",
            tags={"model": config.get("model.name"), "data": config.get("data.input_dir")},
        )
        mlflow.log_params({
            "lr": config.get("training.lr", 1e-4),
            "batch_size": config.get("training.batch_size", 16),
            "effective_batch_size": (
                config.get("training.batch_size", 16)
                * get_world_size()
                * grad_accum_steps
            ),
            "epochs": num_epochs,
            "max_optimizer_steps": optimizer_step_budget or 0,
            "warmup_steps": config.get("training.warmup_steps", 0),
            "scheduler_interval": scheduler_interval(config),
            "polar_height": polar_size[0],
            "polar_width": polar_size[1],
            "cartesian_height": cartesian_size[0],
            "cartesian_width": cartesian_size[1],
            "seed": config.get("training.seed", 42),
            "model": config.get("model.name", "unet"),
            "variant": config.get("model.params.variant", ""),
            "hidden_size": config.get("model.params.hidden_size", 0),
            "num_layers": config.get("model.params.num_layers", 0),
            "num_heads": config.get("model.params.num_heads", 0),
            "precision": precision,
            "polar_weight": config.get("training.loss.polar_weight", 1.0),
            "radial_weight": config.get("training.loss.radial_weight", 0.0),
            "cartesian_weight": config.get("training.loss.cartesian_weight", 0.0),
            "distillation_weight": distillation_weight,
            "num_gpus": get_world_size(),
        })

    # ── Training loop ────────────────────────────────────────────────
    grad_clip_norm = float(config.get("training.grad_clip_norm", 1.0))
    early_stopping_patience = int(
        config.get("training.early_stopping_patience", 0)
    )
    epochs_without_improvement = 0
    if is_main_process() and grad_accum_steps > 1:
        print(f"Using gradient accumulation: {grad_accum_steps} micro-steps per optimizer step")
        print(f"Effective batch size = {config.get('training.batch_size', 16)} × {get_world_size()} × {grad_accum_steps}")

    for epoch in range(start_epoch, num_epochs):
        if (
            optimizer_step_budget is not None
            and global_optimizer_step >= optimizer_step_budget
        ):
            break
        if is_main_process():
            print(
                f"Epoch {epoch+1}/{num_epochs} starting at optimizer step "
                f"{global_optimizer_step}..."
            )

        train_result = train_one_epoch(
            model, train_loader, train_criterion, optimizer, device,
            epoch=epoch, grad_accum_steps=grad_accum_steps,
            scaler=scaler, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
            grad_clip_norm=grad_clip_norm,
            teacher_model=teacher_model,
            scheduler=scheduler,
            step_scheduler=step_scheduler,
            global_optimizer_step=global_optimizer_step,
            max_optimizer_step=optimizer_step_budget,
            return_details=True,
        )
        train_loss = train_result["loss"]
        global_optimizer_step = train_result["global_optimizer_step"]
        val_loss, _ = validate(
            model,
            val_loader,
            val_criterion,
            device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
        )
        if not step_scheduler:
            scheduler.step()

        if is_main_process():
            print(
                f"Epoch {epoch+1}/{num_epochs} | Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Optimizer Step: {global_optimizer_step} | "
                f"RMSE in DB: {rmse_to_dB(np.sqrt(val_loss)):.6f}"
            )
            metrics = {
                "train_loss": train_loss,
                "val_loss": val_loss,
                "lr": optimizer.param_groups[0]["lr"],
                "optimizer_step": global_optimizer_step,
            }
            metrics.update({
                f"train_{name}": value
                for name, value in train_result["components"].items()
                if name != "total"
            })
            mlflow.log_metrics(metrics, step=global_optimizer_step)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_without_improvement = 0
                os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
                torch.save(model_state_dict(model), model_path)
                mlflow.log_artifact(model_path, artifact_path="models")
                print(f"New best model saved at epoch {epoch+1} with val loss {val_loss:.4f}")
            else:
                epochs_without_improvement += 1

            save_training_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                scheduler,
                scaler,
                epoch,
                best_val_loss,
                config,
                global_optimizer_step=global_optimizer_step,
            )

        if is_distributed_training():
            synchronize()

        should_stop = (
            early_stopping_patience > 0
            and epochs_without_improvement >= early_stopping_patience
        )
        if is_distributed_training():
            stop_tensor = torch.tensor(
                int(should_stop), dtype=torch.int32, device=device
            )
            dist.broadcast(stop_tensor, src=0)
            should_stop = bool(stop_tensor.item())
        if should_stop:
            if is_main_process():
                print(f"Early stopping after {epoch + 1} epochs.")
            break
        if train_result["stopped_at_step_budget"]:
            if is_main_process():
                print(
                    f"Reached optimizer-step budget "
                    f"{optimizer_step_budget}."
                )
            break

    # ── Post-processing ──────────────────────────────────────────────
    if config.get("training.postprocess_best", False) and os.path.exists(model_path):
        load_model_state(model, torch.load(model_path, map_location=device))
        _, best_preds = validate(
            model,
            val_loader,
            val_criterion,
            device,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
            collect_predictions=True,
        )
        if is_main_process() and best_preds is not None:
            postprocess_and_plot(
                best_preds,
                config,
                save_dir=config.get("output.wrap_pred_dir"),
                show=False,
            )

    if is_main_process():
        mlflow.end_run()
    if is_distributed_training():
        cleanup_ddp()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--optuna", action="store_true", help="Enable Optuna hyperparameter search")
    parser.add_argument("-c", "--config", default="default_config.json", help="Path to configuration file")
    parser.add_argument("--from_scratch", action="store_true", help="Ignore checkpoint and train from scratch")
    args = parser.parse_args()
    config = get_config(args.config)
    config.set("training.from_scratch", args.from_scratch)
    if args.optuna:
        from tune_transunet import run_search
        run_search(config)
    else:
        main(config)
