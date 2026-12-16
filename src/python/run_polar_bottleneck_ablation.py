"""Fresh, matched 10k-update bottlenecks on the immutable transferred polar backbone.

Run in Debian WSL with .venv-polar-mamba-t210/bin/python. Training, evaluation,
state integrity and exact resume mechanics come from the unchanged ASPP runner.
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


ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ("parallel", "axial_attention", "large_kernel", "axial_mamba")
MODULE_SEED_OFFSETS = {"axial_attention": 2001, "large_kernel": 2002, "axial_mamba": 2003}
DEFAULT_OUTPUT = "output/polar-bottleneck-ablation-20261110-seed42-10k"
CAVEAT = (
    "Augmentation preceded the historical split; the reused backbone has historical "
    "training/selection overlap. These are descriptive comparisons, NOT untouched-test "
    "generalization. The frozen backbone was trained with parallel ASPP and may favor "
    "that architecture. Fresh seed-42 contexts receive the same constant LR and exactly "
    "10000 successful updates, without early stopping; only tuning RMSE selects weights. "
    "A single seed does not establish statistical significance. Smoke runs are not the "
    "authorized full comparison."
)


def build_model(model_module, bottleneck_module, config, reference_state, variant, seed=42):
    """Return a strictly transferred CPU model and reproducible scratch manifest."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown bottleneck: {variant}")
    model, manifest = base.build_initialized_model(model_module, config, reference_state, seed)
    if variant != "parallel":
        params = copy.deepcopy(config.get("bottlenecks")[variant])
        channels = int(config.get("model.params")["widths"][-1])
        module_seed = seed + MODULE_SEED_OFFSETS[variant]
        # manual_seed also affects CUDA: fork every visible CUDA generator, not just CPU.
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
            torch.manual_seed(module_seed)
            with torch.device("cpu"):
                model.context = bottleneck_module.build_bottleneck(variant, channels, params)
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith("context."))
        context = {k: v for k, v in model.state_dict().items() if k.startswith("context.")}
        for key in ("transformer_sha256", "aspp_sha256"):
            manifest.pop(key, None)
        manifest.update({
            "routing": variant, "module_seeds": {variant: module_seed},
            "bottleneck_params": params, "context_sha256": base.state_hash(context),
            "context_tensors": base.state_manifest(context),
            "parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        })
    manifest["variant"] = variant
    manifest["context_parameter_tensors"] = {
        name: {"shape": list(parameter.shape), "parameters": parameter.numel(),
               "trainable": parameter.requires_grad, "sha256": base.tensor_hash(parameter)}
        for name, parameter in model.named_parameters() if name.startswith("context.")
    }
    base.verify_frozen(model, reference_state)
    return model, manifest


def load_bottleneck_module(model_module):
    """Pin active Mamba under the private snapshot package before lazy relative imports."""
    directory = Path(__file__).resolve().parent / "models"
    package = model_module.__package__
    mamba = base._load_module(package + ".polar_mamba", directory / "polar_mamba.py")
    module = base._load_module(package + ".polar_bottlenecks",
                               directory / "polar_bottlenecks.py")
    return module, {
        "polar_mamba_sha256": base.file_hash(mamba.__file__),
        "polar_bottlenecks_sha256": base.file_hash(module.__file__),
        "polar_mamba_module_path": str(Path(mamba.__file__).resolve()),
        "polar_bottlenecks_module_path": str(Path(module.__file__).resolve()),
        "private_package": package,
    }


def validate_config(config, reference):
    expected_model = copy.deepcopy(reference["model"])
    expected_model["params"]["context_routing"] = "parallel"
    if config["model"] != expected_model or config["data"] != reference["data"]:
        raise ValueError("Changed matched backbone architecture/data config")
    required = {
        "seed": 42, "device": "cuda", "batch_size": 2, "val_batch_size": 2,
        "grad_accum_steps": 16, "optimizer": "adamw", "lr": 1e-5, "weight_decay": 5e-5,
        "lr_schedule": "constant", "val_split": reference["training"]["val_split"],
        "precision": "amp_fp16", "grad_clip_norm": 1.0, "num_workers": 0,
        "max_optimizer_steps": 10000, "validation_interval_steps": 500,
        "loss": {"polar_weight": 0.0, "cartesian_weight": 1.0},
    }
    if any(config["training"].get(key) != value for key, value in required.items()):
        raise ValueError("Changed matched 10000-update training settings")
    if set(config["bottlenecks"]) != set(VARIANTS) or config["bottlenecks"]["parallel"]:
        raise ValueError("Expected the complete four-way shortlist and unmodified parallel control")


def write_once(path, value):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Existing identity/manifest mismatch: {path}")
    else:
        base.write_json(path, value)


def seal(value):
    return {**value, "artifact_integrity_sha256": base.fingerprint(value)}


def read_sealed(path):
    value = json.loads(Path(path).read_text())
    digest = value.pop("artifact_integrity_sha256", None)
    if digest != base.fingerprint(value):
        raise ValueError(f"Result artifact integrity mismatch: {path}")
    return {**value, "artifact_integrity_sha256": digest}


def heartbeat(output, variant, step, budget, order, **extra):
    base.write_json(output / "status.json", {
        "phase": "training", "variant": variant, "successful_updates": step, "step": step,
        "budget": budget, "epoch": order.epoch, "cursor": order.cursor,
        "consumed_samples": order.consumed, "consumed_order_sha256": order.consumed_sha256,
        "updated_at": time.time(), "pid": os.getpid(), **extra,
    })


def run_variant(variant, config, model_module, bottleneck_module, reference_state,
                train_dataset, tuning_loader, comparison_loader, wrapper, device,
                output, protocol, steps, interval):
    directory = output / variant
    directory.mkdir(exist_ok=True)
    base.seed_everything(42)
    model, initialization = build_model(model_module, bottleneck_module, config,
                                         reference_state, variant)
    write_once(directory / "initialization.json", initialization)
    write_once(directory / "config.json", config.as_dict())
    model.to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=1e-5, weight_decay=5e-5)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, growth_interval=2000)
    order = base.TrainingOrder(len(train_dataset), 42)
    identity = {"protocol_sha256": base.fingerprint(protocol), "variant": variant,
                "initialization_sha256": base.fingerprint(initialization)}
    latest, best_path = directory / "last.pt", directory / "best.pth"
    result_path = directory / "result.json"
    run_started = time.perf_counter()
    training_seconds, wall_before = 0.0, 0.0
    if result_path.exists() and not latest.exists():
        raise ValueError("Completed result lacks resumable last checkpoint")
    if latest.exists():
        saved = base.load_resume(latest, model, optimizer, scaler, order, identity, steps)
        step, history, best_step = saved["step"], saved["history"], saved["best_step"]
        best_state = saved["best_state"]
        training_seconds, wall_before = saved["training_seconds"], saved["wall_seconds"]
        base.verify_frozen(model, reference_state)
        if result_path.exists():
            result = read_sealed(result_path)
            if (result["status"] != "complete" or result["identity"] != identity
                    or step != steps or result["successful_updates"] != steps
                    or result["last_sha256"] != base.file_hash(latest)
                    or not best_path.exists() or result["best_sha256"] != base.file_hash(best_path)
                    or result["selected_state_sha256"] != base.state_hash(best_state)
                    or result["best_step"] != best_step or result["history"] != history
                    or result["consumed_order_sha256"] != order.consumed_sha256
                    or result["consumed_samples"] != order.consumed
                    or result["training_seconds"] != training_seconds):
                raise ValueError("Completed result/checkpoint/update/order identity mismatch")
            disk_best = torch.load(best_path, map_location="cpu", weights_only=True)
            if base.state_hash(disk_best) != result["selected_state_sha256"]:
                raise ValueError("Completed selected weights differ from resume state")
            model.load_state_dict(disk_best, strict=True)
            base.verify_frozen(model, reference_state)
            del model, optimizer, scaler, best_state, disk_best, saved
            torch.cuda.empty_cache()
            return result
        # Last is authoritative after an interrupted evaluation/save transaction.
        base.atomic_torch_save(best_state, best_path)
        del saved
    else:
        if best_path.exists():
            raise ValueError("Orphan selected checkpoint without resumable state")
        step, best_step = 0, 0
        baseline = base.evaluate(model, tuning_loader, wrapper, device)
        history = [{"step": 0, "tuning": baseline, "training_seconds": 0.0,
                    "consumed_order_sha256": order.consumed_sha256}]
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        base.atomic_torch_save(best_state, best_path)
        base.save_resume(latest, model, optimizer, scaler, order, identity, step, history,
                         best_state, best_step, 0.0, time.perf_counter() - run_started)
    base.write_json(directory / "curves.json", history)
    best = min(row["tuning"]["rmse_db"] for row in history)
    block = []
    heartbeat(output, variant, step, steps, order, phase="ready")
    while step < steps:
        torch.cuda.synchronize(device)
        update_started = time.perf_counter()
        details = base.train_update(model, train_dataset, order, optimizer, scaler, wrapper, device)
        torch.cuda.synchronize(device)
        seconds = time.perf_counter() - update_started
        training_seconds += seconds
        step += 1
        block.append({"step": step, "seconds": seconds, **details})
        # Report only after train_update has confirmed a successful, finite optimizer step.
        heartbeat(output, variant, step, steps, order, training_seconds=training_seconds,
                  seconds_per_update=training_seconds / step, last_update=details)
        if step % interval == 0 or step == steps:
            metrics = base.evaluate(model, tuning_loader, wrapper, device)
            if metrics["rmse_db"] < best:
                best, best_step = metrics["rmse_db"], step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                base.atomic_torch_save(best_state, best_path)
            history.append({"step": step, "tuning": metrics, "updates": block,
                            "training_seconds": training_seconds,
                            "consumed_order_sha256": order.consumed_sha256})
            block = []
            base.verify_frozen(model, reference_state)
            base.save_resume(latest, model, optimizer, scaler, order, identity, step, history,
                             best_state, best_step, training_seconds,
                             wall_before + time.perf_counter() - run_started)
            base.write_json(directory / "curves.json", history)
            print(f"{variant}: {step}/{steps} successful updates; tuning "
                  f"{metrics['rmse_db']:.6f} dB; {training_seconds / step:.3f} s/update",
                  flush=True)
    model.load_state_dict(best_state, strict=True)
    base.verify_frozen(model, reference_state)
    tuning = base.evaluate(model, tuning_loader, wrapper, device)
    if not math.isclose(tuning["rmse_db"], best, rel_tol=1e-6, abs_tol=1e-8):
        raise ValueError("Selected tuning metrics do not reproduce selection history")
    comparison = base.evaluate(model, comparison_loader, wrapper, device)
    timing = base.inference_timing(model, comparison_loader.dataset, wrapper, device)
    result = seal({
        "status": "complete", "mode": protocol["mode"], "variant": variant,
        "successful_updates": step, "best_step": best_step, "tuning": tuning,
        "comparison": comparison, "history": history, "training_seconds": training_seconds,
        "training_seconds_per_update": training_seconds / step,
        "wall_seconds": wall_before + time.perf_counter() - run_started,
        "inference_timing": timing, "parameters": initialization["parameters"],
        "trainable_parameters": initialization["trainable_parameters"],
        "frozen_invariance_verified": True, "backbone_sha256": initialization["backbone_sha256"],
        "last_sha256": base.file_hash(latest), "best_sha256": base.file_hash(best_path),
        "selected_state_sha256": base.state_hash(best_state), "identity": identity,
        "consumed_samples": order.consumed, "consumed_order_sha256": order.consumed_sha256,
        "caveat": CAVEAT,
    })
    base.write_json(result_path, result)
    del model, optimizer, scaler, best_state
    torch.cuda.empty_cache()
    return result


def main(args):
    if os.name != "posix":
        raise RuntimeError("Run in Debian WSL with .venv-polar-mamba-t210/bin/python")
    import fcntl

    if args.smoke and (args.steps, args.interval, args.eval_limit) == (10000, 500, None):
        args.steps, args.interval, args.eval_limit = 2, 1, 4
    smoke = args.smoke or (args.steps, args.interval, args.eval_limit) != (10000, 500, None)
    if not 1 <= args.steps <= 10000:
        raise ValueError("Successful optimizer update budget must be 1..10000")
    if not 1 <= args.interval <= args.steps:
        if smoke and args.interval == 500:
            args.interval = min(500, args.steps)
        else:
            raise ValueError("Validation interval must be 1..steps")
    if args.eval_limit is not None and args.eval_limit < 2:
        raise ValueError("Evaluation limit must be at least two")
    if not smoke and args.only != list(VARIANTS):
        raise ValueError("--only is for smoke only; full comparison must include all variants in order")
    output = Path(args.output).resolve()
    if smoke:
        selected = "-".join(args.only)
        output = output.with_name(
            output.name + f"-smoke-s{args.steps}-i{args.interval}-n{args.eval_limit}-{selected}")
    checkpoint = Path(args.checkpoint).resolve()
    source_dir, reference_dir = Path(args.source_dir).resolve(), Path(args.reference_dir).resolve()
    protected = (source_dir, source_dir.parent, reference_dir, checkpoint.parent,
                 ROOT / "output" / "polar-aspp-ablation-20261106-seed42",
                 reference_dir.parent / "polar-aspp-ablation-20261106-seed42")
    if any(output == path or path in output.parents or output in path.parents for path in protected):
        raise ValueError("Output must be separate from all historical source/checkpoint/output paths")
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / "run.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        lock.close()
        raise
    started = time.perf_counter()
    try:
        if base.file_hash(checkpoint) != base.CHECKPOINT_SHA256:
            raise ValueError("Untouched reference checkpoint SHA256 mismatch")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Exactly one CUDA-visible GPU is required")
        base.write_json(output / "status.json", {
            "phase": "validating", "updated_at": time.time(), "pid": os.getpid()})
        historical_path = reference_dir / "protocol.json"
        reference_path = reference_dir / "cartesian_only" / "config.json"
        historical = json.loads(historical_path.read_text())
        reference = json.loads(reference_path.read_text())
        if historical["trials"] != {"cartesian_only": {
                "polar_weight": 0.0, "cartesian_weight": 1.0}}:
            raise ValueError("Unexpected historical Cartesian-only objective")
        config_module, data_module, geometry, model_module, prior, architecture = (
            base.load_implementations(source_dir, historical))
        bottleneck_module, active_sources = load_bottleneck_module(model_module)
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
        if not isinstance(train_dataset, Subset) or not isinstance(validation, Subset):
            raise ValueError("Expected historical direct Subset membership")
        if (train_dataset.dataset is not validation.dataset
                or [type(t).__name__ for t in validation.dataset.transform.transforms]
                != ["Resize", "ToTensor"]):
            raise ValueError("Dataset must use deterministic Resize/ToTensor only")
        tuning, comparison, splits = base.validate_splits(
            train_dataset, validation, historical, prior.split_positions)
        del train_loader, full_loader

        def loader(positions):
            if args.eval_limit is not None:
                positions = positions[:args.eval_limit]
            return DataLoader(Subset(validation, positions), batch_size=2, shuffle=False,
                              num_workers=0, generator=torch.Generator().manual_seed(42))

        tuning_loader, comparison_loader = loader(tuning), loader(comparison)
        protocol = {
            "format_version": 1, "mode": "smoke" if smoke else "matched_10k_bottleneck_ablation",
            "seed": 42, "steps": args.steps, "interval": args.interval,
            "eval_limit": args.eval_limit, "variants": args.only, "complete_shortlist": list(VARIANTS),
            "config": config_value, "config_file_sha256": base.file_hash(config_path),
            "splits": splits,
            "evaluated_tuning_filenames": splits["tuning_filenames"][:len(tuning_loader.dataset)],
            "evaluated_comparison_filenames":
                splits["comparison_filenames"][:len(comparison_loader.dataset)],
            "checkpoint": str(checkpoint), "checkpoint_sha256": base.CHECKPOINT_SHA256,
            "historical_protocol_sha256": base.file_hash(historical_path),
            "historical_config_sha256": base.file_hash(reference_path),
            "architecture": architecture, "active_bottleneck_sources": active_sources,
            "runner_sha256": base.file_hash(__file__),
            "utility_runner_sha256": base.file_hash(base.__file__),
            "split_implementation_sha256": base.file_hash(prior.__file__),
            "module_seed_offsets": MODULE_SEED_OFFSETS,
            "selection": "Minimum tuning pooled RMSE; strict improvement; earliest tie; step 0 eligible",
            "comparison_policy": "Comparison evaluated only after tuning-only checkpoint selection",
            "optimizer": {"name": "AdamW", "lr": 1e-5, "weight_decay": 5e-5,
                          "microbatch": 2, "accumulation": 16, "clip": 1.0,
                          "schedule": "constant", "early_stopping": False},
            "scaler": {"init_scale": 1024.0, "growth_interval": 2000,
                       "nonfinite_policy": "fail explicitly; never count skipped AMP updates"},
            "runtime": {
                "torch": str(torch.__version__), "cuda": torch.version.cuda,
                "cudnn": torch.backends.cudnn.version(), "gpu": torch.cuda.get_device_name(0),
                "python": sys.version, "tf32": False, "cudnn_benchmark": False,
                "deterministic_algorithms_warn_only": True,
                "determinism_limitation": "FP32 CUDA grid_sample backward can be nondeterministic",
                "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
                "mamba_ssm": importlib.metadata.version("mamba-ssm"),
                "causal_conv1d": importlib.metadata.version("causal-conv1d"),
                "numpy": str(base.np.__version__),
            },
            "caveat": CAVEAT,
        }
        protocol_path = output / "protocol.json"
        if not protocol_path.exists() and (
                any(output.glob("*/last.pt")) or any(output.glob("*/result.json"))):
            raise ValueError("Orphan experiment state without protocol")
        write_once(protocol_path, protocol)
        reference_state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        reference_model = model_module.PolarHybridUNet(config_module.Config(**reference))
        reference_model.load_state_dict(reference_state, strict=True)
        del reference_model
        wrapper = geometry.DifferentiablePolarToCartesian((256, 256)).to(device)
        results = {}
        for variant in args.only:
            results[variant] = run_variant(
                variant, config, model_module, bottleneck_module, reference_state,
                train_dataset, tuning_loader, comparison_loader, wrapper, device,
                output, protocol, args.steps, args.interval)
        if (len({value["consumed_order_sha256"] for value in results.values()}) != 1
                or any(value["successful_updates"] != args.steps
                       or value["consumed_samples"] != args.steps * 2 * 16
                       for value in results.values())):
            raise ValueError("Variants did not consume the same successful-update budget/order")
        reference_result_path = output / "reference.json"
        if reference_result_path.exists():
            untouched = read_sealed(reference_result_path)
            if (untouched["protocol_sha256"] != base.fingerprint(protocol)
                    or untouched["checkpoint_sha256"] != base.CHECKPOINT_SHA256):
                raise ValueError("Completed untouched-reference identity mismatch")
        else:
            base.seed_everything(42)
            reference_model = model_module.PolarHybridUNet(
                config_module.Config(**reference)).to(device)
            reference_model.load_state_dict(reference_state, strict=True)
            untouched = seal({
                "identity": "Untouched selected historical checkpoint; NOT fresh parallel control",
                "protocol_sha256": base.fingerprint(protocol),
                "checkpoint_sha256": base.CHECKPOINT_SHA256,
                "tuning": base.evaluate(reference_model, tuning_loader, wrapper, device),
                "comparison": base.evaluate(reference_model, comparison_loader, wrapper, device),
                "parameters": sum(p.numel() for p in reference_model.parameters()),
                "inference_timing": base.inference_timing(
                    reference_model, comparison_loader.dataset, wrapper, device),
                "caveat": CAVEAT,
            })
            base.write_json(reference_result_path, untouched)
            del reference_model
        if base.file_hash(checkpoint) != base.CHECKPOINT_SHA256:
            raise ValueError("Untouched reference changed during experiment")
        summary_path = output / "summary.json"
        if summary_path.exists():
            summary = read_sealed(summary_path)
            if (summary["protocol_sha256"] != base.fingerprint(protocol)
                    or summary["results"] != results or summary["untouched_reference"] != untouched):
                raise ValueError("Completed summary no longer matches validated artifacts")
        else:
            base.write_json(summary_path, seal({
                "status": "complete", "mode": protocol["mode"],
                "protocol_sha256": base.fingerprint(protocol), "results": results,
                "untouched_reference": untouched, "wall_seconds": time.perf_counter() - started,
                "same_consumed_training_order_verified": True,
                "reference_hash_verified_before_and_after": True, "caveat": CAVEAT,
            }))
        base.write_json(output / "status.json", {
            "phase": "complete", "successful_updates_per_variant": args.steps,
            "variants": args.only, "mode": protocol["mode"], "updated_at": time.time()})
    except BaseException as error:
        unchanged = checkpoint.exists() and base.file_hash(checkpoint) == base.CHECKPOINT_SHA256
        base.write_json(output / "status.json", {
            "phase": "failed", "error_type": type(error).__name__, "error": str(error),
            "reference_hash_unchanged": unchanged, "updated_at": time.time(), "pid": os.getpid()})
        raise
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "polar-bottleneck-ablation.json"))
    parser.add_argument("--source-dir", default=base.DEFAULT_SOURCE)
    parser.add_argument("--reference-dir", default=base.DEFAULT_REFERENCE)
    parser.add_argument("--checkpoint", default=base.DEFAULT_REFERENCE + "/cartesian_only/best.pth")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--interval", type=int, default=500)
    parser.add_argument("--eval-limit", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--only", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    args = parser.parse_args(argv)
    if len(set(args.only)) != len(args.only):
        parser.error("Duplicate variant")
    return args


if __name__ == "__main__":
    main(parse_args())
