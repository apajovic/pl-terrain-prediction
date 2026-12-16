"""Staged fine-tuning of the 10k-update axial-attention polar bottleneck model.

Each invocation runs one named *stage* (LR pilot, decoder adaptation, full-network
refinement, ...) starting from either the completed axial ablation ``last.pt``
(``--parent axial10k``) or the ``best_full.pt``/``last.pt`` state of an earlier stage
(``--parent STAGE:best`` / ``STAGE:last``). Data, split, objective, effective batch,
precision and metrics are those of ``run_polar_bottleneck_ablation.py``, whose helpers
(and the ASPP runner's) are reused without modification. Checkpoint selection and every
schedule decision use the tuning subset only; ``--evaluate-comparison`` evaluates a
completed stage's selected weights on the comparison subset exactly once.

Run in Debian WSL with .venv-polar-mamba-t210/bin/python.
"""

import argparse
import copy
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
from torch.utils.data import DataLoader, Subset

import run_polar_aspp_ablation as base
import run_polar_bottleneck_ablation as bn


ROOT = Path(__file__).resolve().parents[2]
VARIANT = "axial_attention"
DEFAULT_OUTPUT = "output/polar-axial-finetune-20261130"
ABLATION_DIR = "/home/apajovic/pl-terrain-prediction/output/polar-bottleneck-ablation-20261110-seed42-10k"
AXIAL_LAST_SHA256 = "00b92bd4ee125c071287d63bdd9054e92c384373529635c13a27ad9d269d2017"
AXIAL_BEST_SHA256 = "10ec623c3f93efe5cab516583576efce7febba251544dc74c03fc11a2a338a95"
SPLIT_FILENAME_SHA256 = {
    "tuning_filenames_sha256": "fe7873fe33e5",
    "comparison_filenames_sha256": "c39826171256",
    "train_filenames_sha256": "4c39d8c0417b",
}
GROUPS = ("context", "decoder_head", "encoder")
GROUP_PREFIXES = {
    "context": ("context.",),
    "decoder_head": ("decoder.", "head."),
    "encoder": ("stem.", "encoder_stages.", "downsamples."),
}
SCOPES = {
    "context": ("context",),
    "context_decoder": ("context", "decoder_head"),
    "all": GROUPS,
}
FORMAT = "axial-finetune-1"
MICROBATCH, ACCUMULATION, CLIP, WEIGHT_DECAY = 2, 16, 1.0, 5e-5
CAVEAT = (
    "Augmentation preceded the historical split and the transferred backbone has historical "
    "training/selection overlap with the validation images: results are descriptive, NOT "
    "untouched-test generalization. Single seed (42). CUDA FP32 grid_sample backward is "
    "nondeterministic, so resumed runs are not bitwise identical to uninterrupted runs. "
    "All selection/schedule decisions use the tuning subset only."
)


def group_of(name):
    for group, prefixes in GROUP_PREFIXES.items():
        if name.startswith(prefixes):
            return group
    raise ValueError(f"Unrecognized parameter scope: {name}")


def set_trainable(model, scope):
    """Set requires_grad by scope; return per-group parameter counts."""
    groups = SCOPES[scope]
    counts = {group: {"parameters": 0, "trainable": 0} for group in GROUPS}
    for name, parameter in model.named_parameters():
        group = group_of(name)
        parameter.requires_grad_(group in groups)
        counts[group]["parameters"] += parameter.numel()
        counts[group]["trainable"] += parameter.numel() if group in groups else 0
    return counts


def trainable_names(model):
    names = {group: [] for group in GROUPS}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            names[group_of(name)].append(name)
    return {group: values for group, values in names.items() if values}


def build_optimizer(model, lrs, weight_decay=WEIGHT_DECAY):
    """AdamW with one named group per trainable scope, in GROUPS order."""
    names = trainable_names(model)
    parameters = dict(model.named_parameters())
    if set(names) != set(lrs):
        raise ValueError(f"LRs {sorted(lrs)} do not match trainable groups {sorted(names)}")
    groups = []
    for group in GROUPS:
        if group in names:
            if not lrs[group] > 0:
                raise ValueError(f"Nonpositive LR for {group}")
            groups.append({"params": [parameters[n] for n in names[group]], "name": group,
                           "base_lr": float(lrs[group]), "lr": float(lrs[group]),
                           "weight_decay": weight_decay})
    return torch.optim.AdamW(groups, lr=groups[0]["lr"], weight_decay=weight_decay), names


def named_optimizer_state(optimizer_state, param_names):
    """Map a saved optimizer state_dict to {parameter name: state} using saved names."""
    groups = optimizer_state["param_groups"]
    if len(groups) != len(param_names):
        raise ValueError("Saved optimizer groups and parameter names disagree")
    result = {}
    for group, names in zip(groups, param_names):
        if len(group["params"]) != len(names):
            raise ValueError("Saved optimizer group size and parameter names disagree")
        for index, name in zip(group["params"], names):
            if index in optimizer_state["state"]:
                result[name] = optimizer_state["state"][index]
    return result


def carry_optimizer_state(optimizer, model, named_state):
    """Copy AdamW moments by parameter name; parameters without saved state stay fresh."""
    parameters = dict(model.named_parameters())
    carried = []
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            name = next(n for n, p in parameters.items() if p is parameter)
            if name not in named_state:
                continue
            state = {}
            for key, value in named_state[name].items():
                if key == "step":
                    state[key] = value.detach().clone().cpu()
                else:
                    if value.shape != parameter.shape:
                        raise ValueError(f"Optimizer state shape mismatch: {name}.{key}")
                    state[key] = value.detach().clone().to(parameter.device, parameter.dtype)
            optimizer.state[parameter] = state
            carried.append(name)
    return carried


class Schedule:
    """Per-group LR multipliers: linear warm-up, plateau halving, optional cosine decay."""

    def __init__(self, kind, steps, warmup=0, warmup_groups=(), patience=4, factor=0.5,
                 early_stop=8, min_scale=0.0, final_scale=0.0):
        if kind not in ("constant", "plateau", "cosine"):
            raise ValueError(f"Unknown schedule: {kind}")
        self.kind, self.steps, self.warmup = kind, int(steps), int(warmup)
        self.warmup_groups = tuple(warmup_groups)
        self.patience, self.factor, self.early_stop = int(patience), float(factor), early_stop
        self.min_scale, self.final_scale = float(min_scale), float(final_scale)
        self.scale, self.bad, self.since_best, self.best = 1.0, 0, 0, math.inf
        self.reductions = []

    def factor_for(self, group, step):
        """Multiplier for the update following ``step`` completed stage updates."""
        value = self.scale
        if self.warmup and group in self.warmup_groups and step < self.warmup:
            value *= (step + 1) / self.warmup
        if self.kind == "cosine":
            progress = min(step, self.steps) / self.steps
            value *= self.final_scale + (1 - self.final_scale) * 0.5 * (1 + math.cos(math.pi * progress))
        return value

    def initialize(self, rmse):
        self.best = rmse

    def observe(self, rmse, step):
        """Record a tuning validation; return True when early stopping triggers."""
        if rmse < self.best:
            self.best, self.bad, self.since_best = rmse, 0, 0
        else:
            self.bad += 1
            self.since_best += 1
            if self.kind == "plateau" and self.bad >= self.patience:
                new = max(self.scale * self.factor, self.min_scale)
                if new < self.scale:
                    self.reductions.append({"step": step, "from": self.scale, "to": new})
                self.scale, self.bad = new, 0
        return self.early_stop is not None and self.since_best >= self.early_stop

    def state_dict(self):
        return {"scale": self.scale, "bad": self.bad, "since_best": self.since_best,
                "best": self.best, "reductions": list(self.reductions)}

    def load_state_dict(self, state):
        self.scale, self.bad = state["scale"], state["bad"]
        self.since_best, self.best = state["since_best"], state["best"]
        self.reductions = list(state["reductions"])


def apply_lrs(optimizer, schedule, step):
    for group in optimizer.param_groups:
        group["lr"] = group["base_lr"] * schedule.factor_for(group["name"], step)
    return {group["name"]: group["lr"] for group in optimizer.param_groups}


def train_update(model, dataset, order, optimizer, scaler, wrapper, device,
                 microbatch=MICROBATCH, accumulation=ACCUMULATION, clip=CLIP):
    """One accumulated update. Returns details; ``skipped`` marks an AMP overflow skip."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    losses = []
    for _ in range(accumulation):
        samples = [dataset[i] for i in order.next_indices(microbatch)]
        if any(len(sample) != 4 for sample in samples):
            raise ValueError("Training requires Cartesian target and outdoor mask")
        inputs, polar, targets, outdoor = [
            torch.stack(values).to(device) for values in zip(*samples)]
        if not torch.isfinite(inputs).all() or not torch.isfinite(polar).all():
            raise FloatingPointError("Nonfinite dataset tensors")
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            outputs = model(inputs)
        # Raises on nonfinite FP16 outputs; reconstruction and loss are FP32.
        error, mask, count = base.cartesian_errors(outputs, targets, outdoor, wrapper)
        loss = (error.square() * mask).sum() / count
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite Cartesian loss")
        losses.append(loss.item())
        scaler.scale(loss / accumulation).backward()
    scaler.unscale_(optimizer)
    by_group = {group["name"]: group["params"] for group in optimizer.param_groups}
    parameters = [p for params in by_group.values() for p in params]
    if any(p.grad is None for p in parameters):
        raise FloatingPointError("Missing gradients for trainable parameters")
    finite = all(torch.isfinite(p.grad).all() for p in parameters)
    old_scale = scaler.get_scale()
    details = {"train_cartesian_mse": sum(losses) / len(losses), "scale": old_scale}
    if not finite:
        if not scaler.is_enabled():
            raise FloatingPointError("Nonfinite gradients without AMP scaling")
        scaler.step(optimizer)  # skipped internally because inf/nan was found
        scaler.update()
        if scaler.get_scale() >= old_scale:
            raise FloatingPointError("AMP overflow did not reduce the loss scale")
        return {**details, "skipped": True}
    if not any(torch.count_nonzero(p.grad).item() for p in parameters):
        raise FloatingPointError("All trainable gradients are zero")
    group_norms = {name: float(torch.linalg.vector_norm(torch.stack(
        [torch.linalg.vector_norm(p.grad.float()) for p in params])))
        for name, params in by_group.items()}
    norm = torch.nn.utils.clip_grad_norm_(parameters, clip, error_if_nonfinite=True)
    scaler.step(optimizer)
    scaler.update()
    if scaler.get_scale() < old_scale:
        raise FloatingPointError("Unexpected AMP skip after finite gradient check")
    if any(not torch.isfinite(p).all() for p in parameters):
        raise FloatingPointError("Nonfinite updated parameters")
    return {**details, "skipped": False, "gradient_norm": float(norm),
            "group_gradient_norms": group_norms}


def frozen_snapshot(state, scope):
    groups = SCOPES[scope]
    return {k: v.detach().cpu().clone() for k, v in state.items() if group_of(k) not in groups}


def verify_frozen(model, snapshot):
    state = model.state_dict()
    for key, value in snapshot.items():
        if not torch.equal(state[key].detach().cpu(), value):
            raise ValueError(f"Frozen parameter changed: {key}")


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def seal_payload(payload):
    payload = dict(payload)
    payload["integrity_sha256"] = base.checkpoint_integrity(payload)
    return payload


def load_payload(path, expected_sha256=None):
    if expected_sha256 is not None and base.file_hash(path) != expected_sha256:
        raise ValueError(f"Checkpoint file SHA256 mismatch: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    integrity = payload.pop("integrity_sha256", None)
    if integrity != base.checkpoint_integrity(payload):
        raise ValueError(f"Checkpoint state integrity mismatch: {path}")
    return payload


def adapt_ablation_payload(payload, model):
    """Convert the completed axial ablation last.pt into a stage-parent state."""
    if payload.get("format_version") != 1 or payload.get("step") != 10000:
        raise ValueError("Unexpected axial ablation checkpoint format/step")
    if payload["identity"].get("variant") != VARIANT:
        raise ValueError("Ablation checkpoint is not the axial-attention variant")
    names = [n for n, _ in model.named_parameters() if n.startswith("context.")]
    if len(payload["optimizer"]["param_groups"]) != 1:
        raise ValueError("Expected one context optimizer group in the ablation checkpoint")
    return {"model": payload["model"], "optimizer": payload["optimizer"],
            "param_names": [names], "scaler": payload["scaler"], "order": payload["order"],
            "rng": payload["rng"], "global_step": 10000, "trainable_groups": ["context"],
            "skipped_total": 0, "consumed_at_start": payload["order"]["consumed"],
            "lineage": [{"stage": "axial10k", "global_step": 10000}]}


def stage_parent(payload):
    return {"model": payload["model"], "optimizer": payload["optimizer"],
            "param_names": payload["param_names"], "scaler": payload["scaler"],
            "order": payload["order"], "rng": payload["rng"],
            "global_step": payload["global_step"], "trainable_groups": payload["trainable_groups"],
            "skipped_total": payload["skipped_total"],
            "consumed_at_start": payload["order"]["consumed"],
            "lineage": payload["lineage"] + [{"stage": payload["stage"],
                                              "stage_step": payload["step"],
                                              "global_step": payload["global_step"]}]}


def make_payload(stage, settings, identity, model, optimizer, names, scaler, order, schedule,
                 step, parent, skipped, history, best_step, best_state, training_seconds,
                 wall_seconds, stop_reason=None):
    return seal_payload({
        "format_version": FORMAT, "stage": stage, "identity": identity, "settings": settings,
        "step": step, "global_step": parent["global_step"] + step,
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "param_names": [names[g["name"]] for g in optimizer.param_groups],
        "trainable_groups": [g["name"] for g in optimizer.param_groups],
        "scaler": scaler.state_dict(), "order": order.state_dict(),
        "schedule": schedule.state_dict(), "rng": base.capture_rng(),
        "skipped": skipped, "skipped_total": parent["skipped_total"] + skipped,
        "history": history, "best_step": best_step, "best_state": best_state,
        "training_seconds": training_seconds, "wall_seconds": wall_seconds,
        "lineage": parent["lineage"], "stop_reason": stop_reason,
    })


def run_stage(stage, settings, identity, model, parent, train_dataset, tuning_loader, wrapper,
              device, directory, log=print, microbatch=MICROBATCH, accumulation=ACCUMULATION):
    """Train/resume one stage; returns the sealed result. Training mechanics are testable on CPU."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    latest, best_full = directory / "last.pt", directory / "best_full.pt"
    best_path, result_path = directory / "best.pth", directory / "result.json"
    steps, interval = settings["steps"], settings["interval"]
    counts = set_trainable(model, settings["trainable"])
    optimizer, names = build_optimizer(model, settings["lrs"])
    scaler_config = settings["scaler"]
    scaler = torch.amp.GradScaler(device.type, init_scale=scaler_config["init_scale"],
                                  growth_interval=scaler_config["growth_interval"],
                                  enabled=device.type == "cuda")
    order = base.TrainingOrder(len(train_dataset), 42)
    new_groups = [g for g in names if g not in parent["trainable_groups"]]
    warmup_groups = settings.get("warmup_groups") or new_groups
    max_lr = max(settings["lrs"].values())
    schedule = Schedule(settings["schedule"], steps, settings["warmup"], warmup_groups,
                        settings["plateau_patience"], settings["plateau_factor"],
                        settings["early_stop_patience"], settings["min_lr"] / max_lr,
                        settings["final_scale"])
    frozen = frozen_snapshot(parent["model"], settings["trainable"])
    run_started = time.perf_counter()
    if result_path.exists():
        if not latest.exists():
            raise ValueError("Completed result lacks resumable last checkpoint")
        result = bn.read_sealed(result_path)
        if (result["identity"] != identity or result["last_sha256"] != base.file_hash(latest)
                or result["best_sha256"] != base.file_hash(best_path)
                or result["best_full_sha256"] != base.file_hash(best_full)):
            raise ValueError("Completed stage result/checkpoint identity mismatch")
        log(f"{stage}: already complete (best step {result['best_step']}, tuning "
            f"{result['tuning']['rmse_db']:.6f} dB)")
        return result
    if latest.exists():
        saved = load_payload(latest)
        if saved["format_version"] != FORMAT or saved["identity"] != identity:
            raise ValueError("Resume identity mismatch (stage/parent/protocol/runner changed)")
        step, history = saved["step"], saved["history"]
        if (not 0 <= step <= steps or history[0]["step"] != 0 or history[-1]["step"] != step
                or saved["best_step"] != min(history, key=lambda r: r["tuning"]["rmse_db"])["step"]):
            raise ValueError("Invalid resume step/history/selection")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        if [names[g["name"]] for g in optimizer.param_groups] != saved["param_names"]:
            raise ValueError("Resume parameter-group membership mismatch")
        scaler.load_state_dict(saved["scaler"])
        order.load_state_dict(saved["order"], None, microbatch)
        schedule.load_state_dict(saved["schedule"])
        base.restore_rng(saved["rng"])
        skipped, best_step, best_state = saved["skipped"], saved["best_step"], saved["best_state"]
        training_seconds, wall_before = saved["training_seconds"], saved["wall_seconds"]
        stopped = saved.get("stop_reason")
        del saved
        log(f"{stage}: resumed at stage step {step}")
    else:
        if best_path.exists() or best_full.exists():
            raise ValueError("Orphan selected checkpoint without resumable state")
        model.load_state_dict(parent["model"], strict=True)
        named_state = named_optimizer_state(parent["optimizer"], parent["param_names"])
        carried = carry_optimizer_state(optimizer, model, named_state)
        # Every parent moment for a still-trainable parameter must be carried (parameters the
        # parent never stepped, e.g. a step-0 selection after a group was unfrozen, stay fresh).
        expected = {n for g in names.values() for n in g if n in named_state}
        parent_trainable = {n for g in parent["trainable_groups"] if g in names for n in names[g]}
        if set(carried) != expected or not expected <= parent_trainable:
            raise ValueError("Optimizer-state carry-over did not cover the parent's trainable groups")
        scaler.load_state_dict(parent["scaler"])
        order.load_state_dict(parent["order"], None, microbatch)
        base.restore_rng(parent["rng"])
        skipped, step, best_step, training_seconds, wall_before, stopped = 0, 0, 0, 0.0, 0.0, None
        baseline = base.evaluate(model, tuning_loader, wrapper, device)
        history = [{"step": 0, "global_step": parent["global_step"], "tuning": baseline,
                    "training_seconds": 0.0, "lr_scale": schedule.scale,
                    "consumed_order_sha256": order.consumed_sha256}]
        schedule.initialize(baseline["rmse_db"])
        best_state = cpu_state(model)
        base.write_json(directory / "carried_optimizer_state.json", {
            "carried": carried, "fresh_groups": new_groups,
            "fresh_parameters": [n for g in names.values() for n in g if n not in named_state],
            "warmup_groups": list(warmup_groups)})
        payload = make_payload(stage, settings, identity, model, optimizer, names, scaler, order,
                               schedule, 0, parent, 0, history, 0, best_state, 0.0,
                               time.perf_counter() - run_started)
        base.atomic_torch_save(best_state, best_path)
        base.atomic_torch_save(payload, best_full)
        base.atomic_torch_save(payload, latest)
        log(f"{stage}: step 0 tuning {baseline['rmse_db']:.6f} dB (global {parent['global_step']})")
    verify_frozen(model, frozen)
    base.write_json(directory / "curves.json", history)
    block, consecutive_skips = [], 0
    while step < steps and stopped is None:
        lrs = apply_lrs(optimizer, schedule, step)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        details = train_update(model, train_dataset, order, optimizer, scaler, wrapper, device,
                               microbatch, accumulation)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds = time.perf_counter() - started
        training_seconds += seconds
        if details["skipped"]:
            skipped += 1
            consecutive_skips += 1
            log(f"{stage}: AMP overflow skip at step {step} (scale {details['scale']})")
            if consecutive_skips > settings["max_consecutive_amp_skips"]:
                raise FloatingPointError("Too many consecutive AMP overflow skips")
            continue
        consecutive_skips = 0
        step += 1
        block.append({"step": step, "seconds": seconds, "lrs": lrs, **details})
        if step % interval == 0 or step == steps:
            metrics = base.evaluate(model, tuning_loader, wrapper, device)
            improved = metrics["rmse_db"] < schedule.best
            if schedule.observe(metrics["rmse_db"], step):
                stopped = "early_stop"
            norms = [u["gradient_norm"] for u in block]
            history.append({
                "step": step, "global_step": parent["global_step"] + step, "tuning": metrics,
                "updates": block, "training_seconds": training_seconds,
                "lr_scale": schedule.scale, "lrs": lrs,
                "mean_train_cartesian_mse": sum(u["train_cartesian_mse"] for u in block) / len(block),
                "gradient_norm_mean": sum(norms) / len(norms), "gradient_norm_max": max(norms),
                "clipped_fraction": sum(n > CLIP for n in norms) / len(norms),
                "skipped_total": skipped, "consumed_order_sha256": order.consumed_sha256})
            block = []
            verify_frozen(model, frozen)
            if improved:
                best_step, best_state = step, cpu_state(model)
            payload = make_payload(stage, settings, identity, model, optimizer, names, scaler,
                                   order, schedule, step, parent, skipped, history, best_step,
                                   best_state, training_seconds,
                                   wall_before + time.perf_counter() - run_started, stopped)
            if improved:
                base.atomic_torch_save(best_state, best_path)
                base.atomic_torch_save(payload, best_full)
            base.atomic_torch_save(payload, latest)
            base.write_json(directory / "curves.json", history)
            row = history[-1]
            log(f"{stage}: {step}/{steps} (global {row['global_step']}) tuning "
                f"{metrics['rmse_db']:.6f} dB{' *' if improved else ''}; train mse "
                f"{row['mean_train_cartesian_mse']:.3e}; grad mean {row['gradient_norm_mean']:.3f} "
                f"max {row['gradient_norm_max']:.3f}; lr scale {schedule.scale:g}; "
                f"{training_seconds / step:.3f} s/update; skips {skipped}")
        base.write_json(directory / "status.json", {
            "stage": stage, "step": step, "steps": steps, "skipped": skipped,
            "seconds_per_update": training_seconds / max(step, 1), "lrs": lrs,
            "last_update": {k: v for k, v in details.items()}, "updated_at": time.time(),
            "pid": os.getpid()})
    stop_reason = stopped or "budget"
    model.load_state_dict(best_state, strict=True)
    tuning = base.evaluate(model, tuning_loader, wrapper, device)
    selected = next(r for r in history if r["step"] == best_step)["tuning"]["rmse_db"]
    if not math.isclose(tuning["rmse_db"], selected, rel_tol=1e-6, abs_tol=1e-8):
        raise ValueError("Selected tuning metrics do not reproduce selection history")
    result = bn.seal({
        "status": "complete", "stage": stage, "identity": identity, "settings": settings,
        "stop_reason": stop_reason, "successful_updates": step, "skipped_updates": skipped,
        "best_step": best_step, "best_global_step": parent["global_step"] + best_step,
        "start_global_step": parent["global_step"], "tuning": tuning,
        "baseline_tuning_rmse_db": history[0]["tuning"]["rmse_db"],
        "tuning_curve": [{"step": r["step"], "global_step": r["global_step"],
                          "rmse_db": r["tuning"]["rmse_db"], "lr_scale": r["lr_scale"]}
                         for r in history],
        "schedule": schedule.state_dict(), "parameter_counts": counts,
        "trainable_parameters": sum(c["trainable"] for c in counts.values()),
        "training_seconds": training_seconds,
        "training_seconds_per_update": training_seconds / max(step, 1),
        "wall_seconds": wall_before + time.perf_counter() - run_started,
        "selected_state_sha256": base.state_hash(best_state),
        "last_sha256": base.file_hash(latest), "best_sha256": base.file_hash(best_path),
        "best_full_sha256": base.file_hash(best_full), "lineage": parent["lineage"],
        "consumed_samples": order.consumed, "consumed_order_sha256": order.consumed_sha256,
        "caveat": CAVEAT,
    })
    base.write_json(result_path, result)
    log(f"{stage}: complete ({stop_reason}); best step {best_step} tuning {tuning['rmse_db']:.6f} dB")
    return result


def stage_settings(args, config_value):
    lrs = {"context": args.lr_context, "decoder_head": args.lr_decoder, "encoder": args.lr_encoder}
    groups = SCOPES[args.trainable]
    if any(lrs[g] is None for g in groups) or any(lrs[g] is not None for g in GROUPS if g not in groups):
        raise ValueError(f"Give exactly the LRs for trainable scope {args.trainable}: {groups}")
    finetune = config_value["finetune"]
    return {"parent": args.parent, "trainable": args.trainable,
            "lrs": {g: float(lrs[g]) for g in groups}, "steps": args.steps,
            "interval": args.interval, "schedule": args.schedule, "warmup": args.warmup,
            "warmup_groups": args.warmup_groups, "final_scale": args.final_scale,
            "plateau_patience": finetune["plateau_patience"],
            "plateau_factor": finetune["plateau_factor"],
            "early_stop_patience": (finetune["early_stop_patience"]
                                    if args.schedule == "plateau" and not args.no_early_stop else None),
            "min_lr": finetune["min_lr"], "scaler": finetune["scaler"],
            "max_consecutive_amp_skips": finetune["max_consecutive_amp_skips"],
            "microbatch": MICROBATCH, "accumulation": ACCUMULATION, "clip": CLIP,
            "weight_decay": WEIGHT_DECAY, "eval_limit": args.eval_limit}


def validate_config(config_value, reference):
    expected = copy.deepcopy(reference["model"])
    expected["params"]["context_routing"] = "parallel"
    ablation = json.loads((ROOT / "configs" / "polar-bottleneck-ablation.json").read_text())
    training = config_value["training"]
    if (config_value["model"] != expected or config_value["data"] != reference["data"]
            or config_value["bottlenecks"] != {VARIANT: ablation["bottlenecks"][VARIANT]}
            or training["val_split"] != reference["training"]["val_split"]):
        raise ValueError("Changed architecture/data/bottleneck/split config")
    required = {"seed": 42, "batch_size": MICROBATCH, "grad_accum_steps": ACCUMULATION,
                "weight_decay": WEIGHT_DECAY, "grad_clip_norm": CLIP, "precision": "amp_fp16",
                "loss": {"polar_weight": 0.0, "cartesian_weight": 1.0}}
    if any(training.get(k) != v for k, v in required.items()):
        raise ValueError("Changed fixed protocol training settings")


def main(args):
    if os.name != "posix":
        raise RuntimeError("Run in Debian WSL with .venv-polar-mamba-t210/bin/python")
    import fcntl

    smoke = args.smoke or args.eval_limit is not None
    output = Path(args.output).resolve()
    if smoke != ("smoke" in output.name):
        raise ValueError("Smoke/limited runs need an output name containing 'smoke' (and only they)")
    source_dir, reference_dir = Path(args.source_dir).resolve(), Path(args.reference_dir).resolve()
    checkpoint = reference_dir / "cartesian_only" / "best.pth"
    ablation = Path(args.ablation_dir).resolve()
    protected = (source_dir, source_dir.parent, reference_dir, ablation,
                 reference_dir.parent / "polar-aspp-ablation-20261106-seed42")
    if any(output == p or p in output.parents or output in p.parents for p in protected):
        raise ValueError("Output must be separate from all historical source/checkpoint/output paths")
    if not args.stage.replace("-", "").replace("_", "").isalnum():
        raise ValueError("Stage names must be alphanumeric with - or _")
    directory = output / args.stage
    output.mkdir(parents=True, exist_ok=True)
    lock_path = directory / "run.lock"
    directory.mkdir(exist_ok=True)
    lock = lock_path.open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        lock.close()
        raise
    try:
        for path, digest in ((checkpoint, base.CHECKPOINT_SHA256),
                             (ablation / VARIANT / "last.pt", AXIAL_LAST_SHA256),
                             (ablation / VARIANT / "best.pth", AXIAL_BEST_SHA256)):
            if base.file_hash(path) != digest:
                raise ValueError(f"Protected checkpoint SHA256 mismatch: {path}")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Exactly one CUDA-visible GPU is required")
        historical_path = reference_dir / "protocol.json"
        reference_path = reference_dir / "cartesian_only" / "config.json"
        historical = json.loads(historical_path.read_text())
        reference = json.loads(reference_path.read_text())
        config_module, data_module, geometry, model_module, prior, architecture = (
            base.load_implementations(source_dir, historical))
        bottleneck_module, active_sources = bn.load_bottleneck_module(model_module)
        config_path = Path(args.config).resolve()
        config_value = json.loads(config_path.read_text())
        validate_config(config_value, reference)
        base.seed_everything(42)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        device = torch.device("cuda")
        config = config_module.Config(**copy.deepcopy(config_value))
        train_loader, full_loader = data_module.get_dataloaders(config)
        train_dataset, validation = train_loader.dataset, full_loader.dataset
        if (not isinstance(train_dataset, Subset) or not isinstance(validation, Subset)
                or train_dataset.dataset is not validation.dataset
                or [type(t).__name__ for t in validation.dataset.transform.transforms]
                != ["Resize", "ToTensor"]):
            raise ValueError("Expected historical Subset membership with Resize/ToTensor only")
        tuning, comparison, splits = base.validate_splits(
            train_dataset, validation, historical, prior.split_positions)
        for key, prefix in SPLIT_FILENAME_SHA256.items():
            if not splits[key].startswith(prefix):
                raise ValueError(f"Split manifest hash mismatch: {key}")
        del train_loader, full_loader

        def loader(positions):
            if args.eval_limit is not None:
                positions = positions[:args.eval_limit]
            return DataLoader(Subset(validation, positions), batch_size=2, shuffle=False,
                              num_workers=0, generator=torch.Generator().manual_seed(42))

        tuning_loader, comparison_loader = loader(tuning), loader(comparison)
        protocol = {
            "format_version": FORMAT, "mode": "smoke" if smoke else "axial_finetune",
            "variant": VARIANT, "eval_limit": args.eval_limit, "config": config_value,
            "config_file_sha256": base.file_hash(config_path),
            "split_sha256": {k: splits[k] for k in (
                "reference_split_sha256", "train_filenames_sha256", "tuning_filenames_sha256",
                "comparison_filenames_sha256")},
            "reference_checkpoint_sha256": base.CHECKPOINT_SHA256,
            "axial_last_sha256": AXIAL_LAST_SHA256, "axial_best_sha256": AXIAL_BEST_SHA256,
            "historical_protocol_sha256": base.file_hash(historical_path),
            "historical_config_sha256": base.file_hash(reference_path),
            "architecture": architecture, "active_bottleneck_sources": active_sources,
            "utility_runner_sha256": base.file_hash(base.__file__),
            "bottleneck_runner_sha256": base.file_hash(bn.__file__),
            "selection": "Minimum tuning pooled RMSE; strict improvement; step 0 eligible",
            "comparison_policy": "Comparison evaluated once per selected phase-final checkpoint",
            "runtime": {"torch": str(torch.__version__), "cuda": torch.version.cuda,
                        "gpu": torch.cuda.get_device_name(0), "python": sys.version,
                        "mamba_ssm": importlib.metadata.version("mamba-ssm")},
            "caveat": CAVEAT,
        }
        bn.write_once(output / "protocol.json", protocol)
        reference_state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        base.seed_everything(42)
        model, initialization = bn.build_model(model_module, bottleneck_module, config,
                                               reference_state, VARIANT)
        wrapper = geometry.DifferentiablePolarToCartesian((256, 256)).to(device)
        if args.evaluate_comparison:
            evaluate_comparison(args.stage, directory, model, tuning_loader, comparison_loader,
                                wrapper, device, protocol)
            return
        settings = stage_settings(args, config_value)
        if args.parent == "axial10k":
            parent_path, parent_sha = ablation / VARIANT / "last.pt", AXIAL_LAST_SHA256
            parent = adapt_ablation_payload(load_payload(parent_path, parent_sha), model)
        else:
            name, _, which = args.parent.partition(":")
            if which not in ("best", "last") or name == args.stage:
                raise ValueError("--parent must be axial10k or STAGE:best / STAGE:last")
            parent_dir = output / name
            bn.read_sealed(parent_dir / "result.json")  # parents must be completed stages
            parent_path = parent_dir / ("best_full.pt" if which == "best" else "last.pt")
            parent_sha = base.file_hash(parent_path)
            loaded = load_payload(parent_path)
            if loaded["format_version"] != FORMAT:
                raise ValueError("Parent stage checkpoint format mismatch")
            parent = stage_parent(loaded)
            del loaded
        identity = {"protocol_sha256": base.fingerprint(protocol), "stage": args.stage,
                    "settings": settings, "parent_path": str(parent_path),
                    "parent_sha256": parent_sha, "runner_sha256": base.file_hash(__file__)}
        bn.write_once(directory / "stage.json", {
            "identity": identity, "parent_lineage": parent["lineage"],
            "parent_global_step": parent["global_step"],
            "initialization_context_sha256": initialization["context_sha256"],
            "parameter_counts": set_trainable(model, settings["trainable"])})
        model.to(device)
        run_stage(args.stage, settings, identity, model, parent, train_dataset, tuning_loader,
                  wrapper, device, directory, log=lambda text: print(text, flush=True))
        for path, digest in ((checkpoint, base.CHECKPOINT_SHA256),
                             (ablation / VARIANT / "last.pt", AXIAL_LAST_SHA256),
                             (ablation / VARIANT / "best.pth", AXIAL_BEST_SHA256)):
            if base.file_hash(path) != digest:
                raise ValueError(f"Protected checkpoint changed during stage: {path}")
    except BaseException as error:
        base.write_json(directory / "failure.json", {
            "error_type": type(error).__name__, "error": str(error), "updated_at": time.time(),
            "pid": os.getpid()})
        raise
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def evaluate_comparison(stage, directory, model, tuning_loader, comparison_loader, wrapper,
                        device, protocol):
    """One-time comparison evaluation of a completed stage's tuning-selected weights."""
    target = directory / "comparison.json"
    if target.exists():
        print(json.dumps(bn.read_sealed(target), indent=2)[:2000])
        raise ValueError("Comparison already evaluated for this stage; refusing to re-evaluate")
    result = bn.read_sealed(directory / "result.json")
    best_path = directory / "best.pth"
    if base.file_hash(best_path) != result["best_sha256"]:
        raise ValueError("Selected weights differ from the completed stage result")
    state = torch.load(best_path, map_location="cpu", weights_only=True)
    if base.state_hash(state) != result["selected_state_sha256"]:
        raise ValueError("Selected state hash mismatch")
    model.load_state_dict(state, strict=True)
    model.to(device)
    tuning = base.evaluate(model, tuning_loader, wrapper, device)
    if not math.isclose(tuning["rmse_db"], result["tuning"]["rmse_db"], rel_tol=1e-6, abs_tol=1e-8):
        raise ValueError("Selected tuning metrics do not reproduce")
    comparison = base.evaluate(model, comparison_loader, wrapper, device)
    value = bn.seal({
        "stage": stage, "best_step": result["best_step"],
        "best_global_step": result["best_global_step"], "best_sha256": result["best_sha256"],
        "tuning": tuning, "comparison": comparison,
        "inference_timing": base.inference_timing(model, comparison_loader.dataset, wrapper, device),
        "parameters": sum(p.numel() for p in model.parameters()),
        "protocol_sha256": base.fingerprint(protocol), "evaluated_at": time.time(),
        "caveat": CAVEAT})
    base.write_json(target, value)
    print(f"{stage}: tuning {tuning['rmse_db']:.6f} / comparison {comparison['rmse_db']:.6f} dB RMSE; "
          f"comparison MAE {comparison['mae_db']:.6f}; within 0.5 dB "
          f"{comparison['within_0_5_db_fraction']:.4f}", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "polar-axial-finetune.json"))
    parser.add_argument("--source-dir", default=base.DEFAULT_SOURCE)
    parser.add_argument("--reference-dir", default=base.DEFAULT_REFERENCE)
    parser.add_argument("--ablation-dir", default=ABLATION_DIR)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--parent", default="axial10k")
    parser.add_argument("--trainable", choices=tuple(SCOPES), default="context")
    parser.add_argument("--lr-context", type=float)
    parser.add_argument("--lr-decoder", type=float)
    parser.add_argument("--lr-encoder", type=float)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--interval", type=int, default=250)
    parser.add_argument("--schedule", choices=("constant", "plateau", "cosine"), default="constant")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--warmup-groups", nargs="*", choices=GROUPS)
    parser.add_argument("--final-scale", type=float, default=0.0)
    parser.add_argument("--no-early-stop", action="store_true")
    parser.add_argument("--eval-limit", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--evaluate-comparison", action="store_true")
    args = parser.parse_args(argv)
    if not args.evaluate_comparison:
        if not 1 <= args.interval <= args.steps:
            raise SystemExit("--interval must be within 1..steps")
        if args.eval_limit is not None and args.eval_limit < 2:
            raise SystemExit("--eval-limit must be at least 2")
    return args


if __name__ == "__main__":
    main(parse_args())
