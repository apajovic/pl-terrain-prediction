"""Diagnose polar reconstruction and run bounded, resumable objective ablations."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def split_positions(names):
    """Split by source-map prefix so related validation crops stay together."""
    tuning, holdout = [], []
    for position, name in enumerate(names):
        source = name.split("_")[0]
        bucket = int(hashlib.sha256(("polar-improvement-v1:" + source).encode()).hexdigest()[:8], 16)
        (tuning if bucket % 4 == 0 else holdout).append(position)
    if not tuning or not holdout:
        raise ValueError("Both evaluation partitions must be nonempty")
    return tuning, holdout


def blend_mse(moments, alpha):
    """Alpha is Transformer weight; moments contain globally pooled errors."""
    aa, bb, ab, count = moments
    return ((1 - alpha) ** 2 * aa + alpha ** 2 * bb + 2 * alpha * (1 - alpha) * ab) / count


def optimal_blend(moments):
    aa, bb, ab, count = moments
    if count <= 0:
        raise ValueError("Empty blend partition")
    denominator = aa + bb - 2 * ab
    return min(1.0, max(0.0, (aa - ab) / denominator)) if denominator > 0 else 0.0


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plateau_update(value, best, checks, lr_checks, lr, patience, floor):
    if not math.isfinite(value):
        raise ValueError("Nonfinite tuning score")
    if value < best:
        return value, 0, 0, lr
    checks += 1
    lr_checks += 1
    if patience and lr_checks >= patience:
        lr = max(floor, lr * 0.5)
        lr_checks = 0
    return best, checks, lr_checks, lr


def validate_predecessor(previous, current):
    for key in (
        "reference_split_sha256", "checkpoint_sha256", "source_sha256",
        "tuning_filenames", "holdout_filenames", "learning_rate",
    ):
        if previous[key] != current[key]:
            raise ValueError(f"Continuation changed {key}")
    for name, loss in current["trials"].items():
        if previous["trials"].get(name) != loss:
            raise ValueError(f"Continuation changed objective: {name}")


def main(args):
    # Load original model/data implementation, not a silently changed checkout.
    sys.path.insert(0, str(Path(args.source_dir).resolve()))
    from config import get_config
    from data.dataloader import get_dataloaders
    from models import get_model
    from polar_geometry import DifferentiableCartesianToPolar, DifferentiablePolarToCartesian
    from run_polar_radiomamba_comparison import evaluate_best, split_signature
    from train import (
        TerrainRegressionLoss, autocast_context, build_optimizer,
        resume_training, save_training_checkpoint, train_one_epoch,
    )

    class Float32Loss(TerrainRegressionLoss):
        def compute_components(self, outputs, targets, cartesian_targets=None,
                               cartesian_valid_mask=None, teacher_outputs=None):
            with torch.autocast(device_type=outputs.device.type, enabled=False):
                return super().compute_components(
                    outputs.float(), targets.float(),
                    None if cartesian_targets is None else cartesian_targets.float(),
                    None if cartesian_valid_mask is None else cartesian_valid_mask.float(),
                    teacher_outputs,
                )

    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Exclusive ownership is released automatically after process exit.
    import fcntl
    lock = (output / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = get_config(args.reference_config)
    config.set("training.val_batch_size", 8)
    train_loader, full_loader = get_dataloaders(config)
    reference = json.loads(Path(args.reference_result).read_text())
    signature = split_signature(full_loader)
    if signature != reference["validation_split_sha256"]:
        raise ValueError("Reference validation split mismatch")
    dataset = full_loader.dataset.dataset
    indices = full_loader.dataset.indices
    names = [dataset.input_filenames[index] for index in indices]
    tuning_positions, holdout_positions = split_positions(names)

    def loader(positions):
        return DataLoader(
            Subset(dataset, [indices[position] for position in positions]),
            batch_size=8, shuffle=False, num_workers=4, pin_memory=True,
        )

    tuning_loader, holdout_loader = loader(tuning_positions), loader(holdout_positions)
    checkpoint = Path(args.checkpoint).resolve()
    protocol = {
        "reference_split_sha256": signature, "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_hash(checkpoint), "steps_per_trial": args.steps,
        "validation_interval": args.interval, "learning_rate": args.lr,
        "tuning_samples": len(tuning_positions), "holdout_samples": len(holdout_positions),
        "tuning_filenames": [names[i] for i in tuning_positions],
        "holdout_filenames": [names[i] for i in holdout_positions],
        "runner_sha256": file_hash(__file__),
        "source_sha256": {
            str(path.relative_to(args.source_dir)): file_hash(path)
            for path in sorted(Path(args.source_dir).rglob("*.py"))
        },
        "caveat": "Both subsets were previously used for training selection; NOT untouched test sets. Source-map grouping is only within validation, not across original training.",
        "trials": {
            "cartesian_only": {"polar_weight": 0.0, "cartesian_weight": 1.0},
            "cartesian_auxiliary": {"polar_weight": 0.1, "radial_weight": 0.5, "cartesian_weight": 1.0},
            "original_objective": config.get("training.loss"),
        },
    }
    if args.only:
        unknown = set(args.only) - protocol["trials"].keys()
        if unknown:
            raise ValueError(f"Unknown trials: {unknown}")
        protocol["trials"] = {
            name: loss for name, loss in protocol["trials"].items() if name in args.only
        }
    predecessor = None
    if args.continue_from:
        predecessor_dir = Path(args.continue_from).resolve()
        if predecessor_dir == output:
            raise ValueError("Continuation requires a separate output directory")
        predecessor = json.loads((predecessor_dir / "protocol.json").read_text())
        validate_predecessor(predecessor, protocol)
        protocol["continuation"] = {
            "directory": str(predecessor_dir),
            "protocol_sha256": fingerprint(predecessor),
            "checkpoints": {
                name: {
                    "last_sha256": file_hash(predecessor_dir / name / "last.pt"),
                    "best_sha256": file_hash(predecessor_dir / name / "best.pth"),
                }
                for name in protocol["trials"]
            },
        }
    if args.early_stopping_patience or args.lr_patience:
        protocol["plateau"] = {
            "early_stopping_patience": args.early_stopping_patience,
            "lr_patience": args.lr_patience, "min_lr": args.min_lr,
        }
    manifest = output / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_text()) != protocol:
        raise ValueError("Existing experiment has a different protocol")
    write_json(manifest, protocol)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    wrapper = DifferentiablePolarToCartesian((256, 256)).to(device)
    unwrapper = DifferentiableCartesianToPolar((256, 768)).to(device)

    def load_model(model_config, path):
        model = get_model(model_config).to(device)
        state = torch.load(path, map_location=device, weights_only=True)
        model.load_state_dict(state, strict=True)
        return model

    diagnostics_path = output / "diagnostics.json"
    if not diagnostics_path.exists() and predecessor is None:
        write_json(output / "status.json", {"phase": "diagnostics", "pid": os.getpid()})
        transformer = load_model(config, checkpoint).eval()
        legacy_config = get_config(args.legacy_config)
        legacy_path = Path(legacy_config.get("evaluation.model_path"))
        legacy = load_model(legacy_config, legacy_path).eval()
        moments = torch.zeros(2, 4, dtype=torch.float64, device=device)
        reconstruction = torch.zeros(3, dtype=torch.float64, device=device)
        radial_errors = torch.zeros(8, 4, dtype=torch.float64, device=device)
        angular_errors = torch.zeros(8, 3, dtype=torch.float64, device=device)
        yy, xx = torch.meshgrid(
            torch.arange(256, device=device), torch.arange(256, device=device),
            indexing="ij",
        )
        radius = ((yy - 128).square() + (xx - 128).square()).float().sqrt()[None, None]
        angle = torch.remainder(torch.atan2((yy - 128).float(), (xx - 128).float()), 2 * math.pi)[None, None]
        is_tuning = torch.zeros(len(names), dtype=torch.bool, device=device)
        is_tuning[tuning_positions] = True
        offset = 0
        for inputs, polar_targets, targets, outdoor in full_loader:
            inputs, polar_targets, targets, outdoor = [
                value.to(device) for value in (inputs, polar_targets, targets, outdoor)
            ]
            # Legacy receives original Cartesian building image, not the polar input.
            cartesian_inputs = torch.stack([
                dataset._load_resized_tensor(
                    os.path.join(legacy_config.get("data.input_dir"), dataset._cartesian_filename(name)),
                    (256, 256),
                )
                for name in names[offset:offset + len(inputs)]
            ]).to(device)
            with torch.inference_mode():
                with autocast_context(device, True, torch.float16):
                    polar_predictions = transformer(inputs)
                    mamba_predictions = legacy(cartesian_inputs)
                wrapped = wrapper(polar_predictions.float())
                mask = outdoor * wrapper.circle_mask
                stored_roundtrip = wrapper(polar_targets.float())
                tensor_roundtrip = wrapper(unwrapper(targets.float()))
                reconstruction[0] += ((stored_roundtrip - targets).square() * mask).sum(dtype=torch.float64)
                reconstruction[1] += ((tensor_roundtrip - targets).square() * mask).sum(dtype=torch.float64)
                reconstruction[2] += mask.sum(dtype=torch.float64)
                a, b = mamba_predictions.float() - targets, wrapped - targets
                for band in range(8):
                    radial_mask = mask * (radius >= band * 16) * (
                        radius <= 128 if band == 7 else radius < (band + 1) * 16
                    )
                    radial_errors[band] += torch.stack((
                        (a.square() * radial_mask).sum(dtype=torch.float64),
                        (b.square() * radial_mask).sum(dtype=torch.float64),
                        ((stored_roundtrip - targets).square() * radial_mask).sum(dtype=torch.float64),
                        radial_mask.sum(dtype=torch.float64),
                    ))
                    angular_mask = mask * (angle >= band * math.pi / 4) * (angle < (band + 1) * math.pi / 4)
                    angular_errors[band] += torch.stack((
                        (a.square() * angular_mask).sum(dtype=torch.float64),
                        (b.square() * angular_mask).sum(dtype=torch.float64),
                        angular_mask.sum(dtype=torch.float64),
                    ))
                batch_groups = is_tuning[offset:offset + len(inputs)]
                for group, selection in enumerate((batch_groups, ~batch_groups)):
                    selected_mask = mask * selection[:, None, None, None]
                    moments[group] += torch.stack((
                        (a.square() * selected_mask).sum(dtype=torch.float64),
                        (b.square() * selected_mask).sum(dtype=torch.float64),
                        (a * b * selected_mask).sum(dtype=torch.float64),
                        selected_mask.sum(dtype=torch.float64),
                    ))
            offset += len(inputs)
            if offset % 1024 == 0:
                print(f"Diagnostics {offset}/{len(names)}", flush=True)
        if offset != 8437 or int(reconstruction[2].item()) != 311725884:
            raise ValueError("Incomplete diagnostic sample/pixel coverage")
        measured = moments.cpu().tolist()
        alpha = optimal_blend(measured[0])
        blends = {
            label: {
                "mamba_rmse_db": math.sqrt(blend_mse(row, 0)) * 87,
                "transformer_rmse_db": math.sqrt(blend_mse(row, 1)) * 87,
                "selected_blend_rmse_db": math.sqrt(blend_mse(row, alpha)) * 87,
                "moments": row,
            }
            for label, row in zip(("tuning", "holdout"), measured)
        }
        del transformer, legacy
        torch.cuda.empty_cache()
        # Target fitting is a representation diagnostic, never a trained predictor.
        # Rebuild sampling grids outside inference_mode for autograd.
        wrapper = DifferentiablePolarToCartesian((256, 256)).to(device)
        unwrapper = DifferentiableCartesianToPolar((256, 768)).to(device)
        selected = tuning_positions[:64]
        fitted_sums = [0.0, 0.0, 0.0]
        for _, _, targets, outdoor in loader(selected):
            targets, outdoor = targets.to(device), outdoor.to(device)
            polar = torch.nn.Parameter(unwrapper(targets).detach())
            fit_optimizer = torch.optim.Adam([polar], lr=0.01)
            with torch.no_grad():
                initial = wrapper(polar)
                mask = outdoor * wrapper.circle_mask
                fitted_sums[0] += ((initial - targets).square() * mask).sum(dtype=torch.float64).item()
            best_polar = polar.detach().clone()
            best_loss = float("inf")
            for _ in range(100):
                fit_optimizer.zero_grad(set_to_none=True)
                loss = ((wrapper(polar) - targets).square() * mask).sum() / mask.sum()
                if loss.item() < best_loss:
                    best_loss = loss.item()
                    best_polar.copy_(polar.detach())
                loss.backward()
                fit_optimizer.step()
            with torch.no_grad():
                final = wrapper(polar)
                final_loss = ((final - targets).square() * mask).sum() / mask.sum()
                if final_loss.item() < best_loss:
                    best_polar.copy_(polar.detach())
                fitted_sums[1] += ((wrapper(best_polar) - targets).square() * mask).sum(dtype=torch.float64).item()
                fitted_sums[2] += mask.sum(dtype=torch.float64).item()
        recon = reconstruction.cpu().tolist()
        write_json(diagnostics_path, {
            "samples": offset, "valid_pixels": int(recon[2]),
            "stored_polar_target_roundtrip_rmse_db": math.sqrt(recon[0] / recon[2]) * 87,
            "tensor_roundtrip_rmse_db": math.sqrt(recon[1] / recon[2]) * 87,
            "selected_transformer_blend_weight": alpha, "blends": blends,
            "radial_bands": [
                {
                    "radius_pixels": [band * 16, (band + 1) * 16],
                    "pixels": int(row[3]),
                    "mamba_rmse_db": math.sqrt(row[0] / row[3]) * 87,
                    "transformer_rmse_db": math.sqrt(row[1] / row[3]) * 87,
                    "stored_target_roundtrip_rmse_db": math.sqrt(row[2] / row[3]) * 87,
                }
                for band, row in enumerate(radial_errors.cpu().tolist())
            ],
            "angular_sectors": [
                {
                    "angle_degrees": [band * 45, (band + 1) * 45],
                    "pixels": int(row[2]),
                    "mamba_rmse_db": math.sqrt(row[0] / row[2]) * 87,
                    "transformer_rmse_db": math.sqrt(row[1] / row[2]) * 87,
                }
                for band, row in enumerate(angular_errors.cpu().tolist())
            ],
            "freely_fitted_polar": {
                "samples": len(selected), "updates": 100,
                "initial_rmse_db": math.sqrt(fitted_sums[0] / fitted_sums[2]) * 87,
                "fitted_rmse_db": math.sqrt(fitted_sums[1] / fitted_sums[2]) * 87,
                "caveat": "Direct target fitting on 64 tuning images; not generalization, not proof of an irreducible error floor",
            },
        })
    if args.diagnostics_only:
        write_json(output / "status.json", {"phase": "diagnostics_complete", "pid": os.getpid()})
        return

    for name, loss_settings in protocol["trials"].items():
        directory = output / name
        directory.mkdir(exist_ok=True)
        result_path = directory / "result.json"
        if result_path.exists() and json.loads(result_path.read_text())["status"] == "complete":
            continue
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        np.random.seed(42)
        random.seed(42)
        # Recreate the shuffled loader for identical initial sample ordering.
        trial_config = get_config(args.reference_config)
        trial_config.set("training.lr", args.lr)
        trial_config.set("training.loss", loss_settings)
        trial_config.set("training.val_batch_size", 8)
        train_loader, _ = get_dataloaders(trial_config)
        model = load_model(trial_config, checkpoint)
        optimizer = build_optimizer(model, trial_config)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        scaler = torch.amp.GradScaler("cuda")
        criterion = Float32Loss(**loss_settings, cartesian_output_size=(256, 256))
        latest = directory / "last.pt"
        best_path = directory / "best.pth"
        if predecessor is not None and not latest.exists():
            source = Path(args.continue_from).resolve() / name
            inherited = torch.load(source / "last.pt", map_location="cpu", weights_only=False)
            if inherited["training_state"]["protocol_sha256"] != fingerprint(predecessor):
                raise ValueError("Predecessor checkpoint/protocol mismatch")
            if args.steps <= inherited["global_optimizer_step"]:
                raise ValueError("Continuation budget must exceed saved step")
            if inherited["best_val_loss"] != inherited["training_state"]["history"][-1].get("tuning_mse"):
                # The best weights can predate the latest weights, so preserve both.
                print(f"{name}: resuming latest state and retaining earlier best weights", flush=True)
            inherited["training_state"]["protocol_sha256"] = fingerprint(protocol)
            inherited["config"] = trial_config.as_dict()
            shutil.copy2(source / "best.pth", best_path)
            temporary = latest.with_suffix(".tmp")
            torch.save(inherited, temporary)
            os.replace(temporary, latest)
            del inherited
        block, best, resumed, step, state = resume_training(
            str(latest), None, model, optimizer, scheduler, scaler, device,
            return_training_state=True,
        )
        if resumed:
            if state["protocol_sha256"] != fingerprint(protocol):
                raise ValueError("Resume protocol mismatch")
            torch.set_rng_state(state["torch_rng"].cpu())
            torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda_rng"]])
            train_loader.generator.set_state(state["loader_rng"].cpu())
            random.setstate(state["python_rng"])
            np.random.set_state(state["numpy_rng"])
        history = state.get("history", [])
        checks = int(state.get("checks_without_improvement", 0))
        lr_checks = int(state.get("lr_checks_without_improvement", 0))
        if not resumed:
            baseline = evaluate_best(model, tuning_loader, device, (256, 256), True)
            best = baseline["masked_cartesian_mse"]
            torch.save(model.state_dict(), best_path)
            history.append({"step": 0, "tuning_mse": best})
        write_json(directory / "config.json", trial_config.as_dict())

        def save_state():
            saved_state = {
                "protocol_sha256": fingerprint(protocol), "history": history,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
                "loader_rng": train_loader.generator.get_state(),
                "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
                "checks_without_improvement": checks,
                "lr_checks_without_improvement": lr_checks,
            }
            save_training_checkpoint(
                str(latest), model, optimizer, scheduler, scaler, block - 1,
                best, trial_config, global_optimizer_step=step, training_state=saved_state,
            )
            write_json(result_path, {
                "status": "running", "trial": name, "step": step,
                "best_tuning_rmse_db": math.sqrt(best) * 87, "history": history,
                "lr": optimizer.param_groups[0]["lr"],
                "checks_without_improvement": checks,
            })

        save_state()
        while step < args.steps and (
            not args.early_stopping_patience or checks < args.early_stopping_patience
        ):
            write_json(output / "status.json", {
                "phase": "fine_tuning", "trial": name, "step": step,
                "budget": args.steps, "pid": os.getpid(), "updated_at": time.time(),
                "lr": optimizer.param_groups[0]["lr"],
                "checks_without_improvement": checks,
            })
            details = train_one_epoch(
                model, train_loader, criterion, optimizer, device, epoch=block,
                grad_accum_steps=int(trial_config.get("training.grad_accum_steps")),
                scaler=scaler, amp_enabled=True,
                grad_clip_norm=float(trial_config.get("training.grad_clip_norm")),
                global_optimizer_step=step,
                max_optimizer_step=min(args.steps, step + args.interval),
                return_details=True,
            )
            previous_step = step
            step = details["global_optimizer_step"]
            block += 1
            if step <= previous_step:
                raise RuntimeError("Training made no optimizer-step progress")
            metrics = evaluate_best(model, tuning_loader, device, (256, 256), True)
            value = metrics["masked_cartesian_mse"]
            previous_best = best
            best, checks, lr_checks, next_lr = plateau_update(
                value, best, checks, lr_checks, optimizer.param_groups[0]["lr"],
                args.lr_patience, args.min_lr,
            )
            for group in optimizer.param_groups:
                group["lr"] = next_lr
            if value < previous_best:
                temporary = best_path.with_suffix(".tmp")
                torch.save(model.state_dict(), temporary)
                os.replace(temporary, best_path)
            history.append({
                "step": step, "tuning_mse": value, "train_loss": details["loss"],
                "lr": next_lr, "checks_without_improvement": checks,
            })
            save_state()
            print(f"{name}: {step}/{args.steps}; tuning RMSE={math.sqrt(value) * 87:.6f}", flush=True)
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True), strict=True)
        holdout = evaluate_best(model, holdout_loader, device, (256, 256), True)
        write_json(result_path, {
            "status": "complete", "trial": name, "step": step,
            "best_tuning_rmse_db": math.sqrt(best) * 87,
            "holdout_rmse_db": math.sqrt(holdout["masked_cartesian_mse"]) * 87,
            "holdout_metrics": holdout, "history": history,
            "stop_reason": (
                "early_stopping"
                if args.early_stopping_patience and checks >= args.early_stopping_patience
                else "step_cap"
            ),
        })
        del model, optimizer, scheduler, scaler
        torch.cuda.empty_cache()
    write_json(output / "status.json", {"phase": "complete", "updated_at": time.time()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--reference-config", required=True)
    parser.add_argument("--reference-result", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--legacy-config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--interval", type=int, default=250)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--diagnostics-only", action="store_true")
    parser.add_argument("--continue-from")
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--early-stopping-patience", type=int, default=0)
    parser.add_argument("--lr-patience", type=int, default=0)
    parser.add_argument("--min-lr", type=float, default=2e-6)
    arguments = parser.parse_args()
    if arguments.steps < 1 or arguments.interval < 1 or arguments.lr <= 0:
        parser.error("Steps, interval, and learning rate must be positive")
    if min(arguments.early_stopping_patience, arguments.lr_patience) < 0:
        parser.error("Patience must be nonnegative")
    if not 0 < arguments.min_lr <= arguments.lr:
        parser.error("Minimum learning rate must be positive and no greater than initial LR")
    if arguments.continue_from and arguments.diagnostics_only:
        parser.error("Continuation cannot request diagnostics-only")
    main(arguments)
