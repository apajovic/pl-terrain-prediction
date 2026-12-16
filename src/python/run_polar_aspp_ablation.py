"""Matched, bounded scratch-context ASPP screening on a frozen polar backbone."""

import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import types

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset


CHECKPOINT_SHA256 = "db57c8a78027237c473289097df4c747da67cfbb8b8efd0299f5ff6d0cb3e884"
SPLIT_SHA256 = "c064006528b85c0962555de456d9521816a317d8d5937194485688af3e52ff67"
VARIANTS = ("parallel", "sequential", "transformer_only")
BACKBONE_PREFIXES = ("stem.", "encoder_stages.", "downsamples.", "decoder.", "head.")
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = "/home/apajovic/pl-terrain-prediction/output/polar-medium-transformer-continuation/source"
DEFAULT_REFERENCE = "/home/apajovic/pl-terrain-prediction/output/polar-cartesian-continuation-20261104"
CAVEAT = (
    "Augmentation preceded the historical split, and the reused backbone has historical "
    "training/selection overlap: these are descriptive comparisons, NOT untouched-test "
    "generalization. The frozen encoder/decoder were trained with parallel ASPP and may "
    "favor it. Parallel versus sequential changes fusion/bypasses as well as routing; "
    "sequential versus Transformer-only tests ASPP before attention more directly. "
    "Constant fine-tuning LR 1e-5 may undertrain scratch contexts; inspect stabilization "
    "before proposing a separately authorized matched multi-seed/adaptation follow-up."
)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def names_hash(names):
    return hashlib.sha256("\n".join(names).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def atomic_torch_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def tensor_hash(tensor):
    tensor = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tensor.dtype).encode())
    digest.update(str(tuple(tensor.shape)).encode())
    digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def state_manifest(state):
    return {key: {"shape": list(value.shape), "dtype": str(value.dtype),
                  "sha256": tensor_hash(value)} for key, value in sorted(state.items())}


def state_hash(state):
    return fingerprint(state_manifest(state))


def checkpoint_integrity(value):
    """Hash nested optimizer/scaler/RNG/order state, not just model weights."""
    digest = hashlib.sha256()

    def visit(item):
        digest.update(type(item).__name__.encode())
        if isinstance(item, torch.Tensor):
            digest.update(tensor_hash(item).encode())
        elif isinstance(item, np.ndarray):
            digest.update(str(item.dtype).encode())
            digest.update(str(item.shape).encode())
            digest.update(item.tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=repr):
                visit(key)
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            for part in item:
                visit(part)
        else:
            digest.update(repr(item).encode())

    visit(value)
    return digest.hexdigest()


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    if Path(module.__file__).resolve() != Path(path).resolve():
        raise ValueError(f"Imported wrong module: {name}")
    return module


def _package(name, directory):
    module = types.ModuleType(name)
    module.__path__ = [str(directory)]
    sys.modules[name] = module


def verify_architecture(source_dir, active_model):
    """Allow only routing edits; all other immutable architecture ASTs match."""
    source_dir, active_model = Path(source_dir), Path(active_model)
    original = ast.parse((source_dir / "models" / "polar_hybrid.py").read_text())
    current = ast.parse(active_model.read_text())
    changes = []
    for tree in (original, current):
        for node in tree.body:
            if not isinstance(node, ast.ClassDef) or node.name != "HybridContext":
                continue
            if tree is current:
                for method in node.body:
                    if not isinstance(method, ast.FunctionDef):
                        continue
                    body = []
                    for statement in method.body:
                        text = ast.unparse(statement)
                        if (isinstance(statement, ast.Assign)
                                and any(ast.unparse(t) == "self.routing" for t in statement.targets)):
                            changes.append("routing attribute")
                            continue
                        if isinstance(statement, ast.If) and "self.routing" in ast.unparse(statement.test):
                            changes.append(f"{method.name}: {ast.unparse(statement.test)}")
                            continue
                        if isinstance(statement, ast.Assign):
                            for child in ast.walk(statement):
                                if isinstance(child, ast.IfExp) and isinstance(child.test, ast.BoolOp):
                                    tests = child.test.values
                                    if len(tests) == 2 and ast.unparse(tests[1]) == "self.routing != 'parallel'":
                                        child.test = tests[0]
                                        changes.append("nonparallel fusion removal")
                        body.append(statement)
                    method.body = body
    if not changes or ast.dump(original) != ast.dump(current):
        raise ValueError("Architecture differs from snapshot beyond HybridContext routing")
    return {"allowed_ast_changes": changes, "snapshot_model_sha256": file_hash(
        source_dir / "models" / "polar_hybrid.py"),
        "active_model_sha256": file_hash(active_model)}


def load_implementations(source_dir, historical_protocol):
    source_dir = Path(source_dir).resolve()
    actual = {p.relative_to(source_dir).as_posix(): file_hash(p)
              for p in sorted(source_dir.rglob("*.py"))}
    if actual != historical_protocol["source_sha256"]:
        raise ValueError("Immutable source file membership/hash mismatch")
    active_model = Path(__file__).resolve().parent / "models" / "polar_hybrid.py"
    architecture = verify_architecture(source_dir, active_model)
    # Never execute an eager models/__init__.py or reuse a cached models module.
    package = "_aspp_immutable"
    for name in list(sys.modules):
        if name == package or name.startswith(package + "."):
            del sys.modules[name]
    _package(package, source_dir)
    _package(package + ".models", source_dir / "models")
    _package(package + ".data", source_dir / "data")
    config = _load_module(package + ".config", source_dir / "config.py")
    data = _load_module(package + ".data.dataloader", source_dir / "data" / "dataloader.py")
    geometry = _load_module(package + ".polar_geometry", source_dir / "polar_geometry.py")
    model = _load_module(package + ".models.polar_hybrid", active_model)
    improvement = _load_module("_aspp_split_prior", Path(__file__).with_name("run_polar_improvement.py"))
    if Path(sys.modules[package + ".models.polar_transunet"].__file__).resolve() != (
            source_dir / "models" / "polar_transunet.py").resolve():
        raise ValueError("Wrong immutable polar_transunet dependency")
    architecture["active_module_path"] = str(Path(model.__file__).resolve())
    architecture["dependency_source_sha256"] = actual
    architecture["split_implementation_sha256"] = file_hash(improvement.__file__)
    return config, data, geometry, model, improvement, architecture


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if len(state["cuda"]) != torch.cuda.device_count():
        raise ValueError("CUDA RNG device count changed")
    if state["cuda"]:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def build_initialized_model(model_module, config, reference_state, seed=42):
    """Strict backbone transfer plus construction-order-independent scratch modules."""
    params = config.get("model.params")
    channels = int(params["widths"][-1])
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        torch.manual_seed(seed)
        model = model_module.PolarHybridUNet(config)
        torch.manual_seed(seed + 1001)
        model.context.global_mixer = model_module.PolarTransformerMixer(
            channels, num_layers=params["transformer_layers"],
            num_heads=params["transformer_heads"], mlp_ratio=params["transformer_mlp_ratio"],
            dropout=params["dropout_rate"], independent_layer_init=True)
        if model.context.multiscale is not None:
            torch.manual_seed(seed + 1002)
            model.context.multiscale = model_module.PolarASPP(channels, rate=params["aspp_rate"])
        if model.context.routing == "parallel":
            torch.manual_seed(seed + 1003)
            model.context.project = model_module.HybridContext(channels, params).project
    current = model.state_dict()
    copied = {key for key in current if key.startswith(BACKBONE_PREFIXES)}
    expected = {key for key in reference_state if key.startswith(BACKBONE_PREFIXES)}
    if copied != expected or any(not k.startswith(("context.",) + BACKBONE_PREFIXES)
                                 for k in set(current) | set(reference_state)):
        raise ValueError("Backbone transfer key mismatch/unrecognized scope")
    for key in copied:
        if (current[key].shape != reference_state[key].shape
                or current[key].dtype != reference_state[key].dtype):
            raise ValueError(f"Backbone transfer tensor mismatch: {key}")
        current[key] = reference_state[key].detach().clone()
    model.load_state_dict(current, strict=True)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("context."))
    verify_frozen(model, reference_state)
    context = {k: v for k, v in model.state_dict().items() if k.startswith("context.")}
    manifest = {
        "seed": seed, "module_seeds": {"transformer": seed + 1001, "aspp": seed + 1002,
                                       "parallel_fusion": seed + 1003},
        "routing": model.context.routing, "context_sha256": state_hash(context),
        "context_tensors": state_manifest(context),
        "transformer_sha256": state_hash(model.context.global_mixer.state_dict()),
        "aspp_sha256": (state_hash(model.context.multiscale.state_dict())
                       if model.context.multiscale is not None else None),
        "copied_keys": sorted(copied),
        "excluded_reference_context_keys": sorted(set(reference_state) - expected),
        "backbone_sha256": state_hash({k: reference_state[k] for k in copied}),
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "transfer_scope": "Strict exact stem/encoder/downsamples/decoder/head; entire context scratch",
    }
    return model, manifest


def verify_frozen(model, reference_state):
    state = model.state_dict()
    for key in state:
        if key.startswith(BACKBONE_PREFIXES) and not torch.equal(
                state[key].detach().cpu(), reference_state[key].detach().cpu()):
            raise ValueError(f"Frozen backbone changed: {key}")
    for name, parameter in model.named_parameters():
        if parameter.requires_grad != name.startswith("context."):
            raise ValueError(f"Incorrect trainable scope: {name}")


class TrainingOrder:
    """Explicit permutation and consumed cursor; no prefetched/dropped cursor."""

    def __init__(self, size, seed=42):
        if size < 1:
            raise ValueError("Empty training dataset")
        self.size, self.seed = size, seed
        self.generator = torch.Generator().manual_seed(seed)
        self.epoch, self.cursor, self.consumed = 0, 0, 0
        self.order = torch.randperm(size, generator=self.generator).tolist()
        self.consumed_sha256 = hashlib.sha256(b"").hexdigest()

    def next_indices(self, batch_size):
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        result = []
        while len(result) < batch_size:
            if self.cursor == self.size:
                self.epoch += 1
                self.cursor = 0
                self.order = torch.randperm(self.size, generator=self.generator).tolist()
            count = min(batch_size - len(result), self.size - self.cursor)
            result.extend(self.order[self.cursor:self.cursor + count])
            self.cursor += count
        self.consumed += len(result)
        self.consumed_sha256 = fingerprint([self.consumed_sha256, result])
        return result

    def state_dict(self):
        return {"size": self.size, "seed": self.seed, "epoch": self.epoch,
                "cursor": self.cursor, "consumed": self.consumed, "order": list(self.order),
                "generator": self.generator.get_state(),
                "consumed_sha256": self.consumed_sha256}

    def load_state_dict(self, state, expected_consumed=None, batch_size=2):
        if state["size"] != self.size or state["seed"] != self.seed:
            raise ValueError("Resume training membership/seed mismatch")
        if expected_consumed is not None and state["consumed"] != expected_consumed:
            raise ValueError("Resume step/data cursor mismatch")
        if state["consumed"] < 0 or state["consumed"] % batch_size:
            raise ValueError("Invalid resume consumed count")
        replay = TrainingOrder(self.size, self.seed)
        for _ in range(state["consumed"] // batch_size):
            replay.next_indices(batch_size)
        if checkpoint_integrity(replay.state_dict()) != checkpoint_integrity(state):
            raise ValueError("Resume permutation/cursor/history/generator mismatch")
        self.epoch, self.cursor, self.consumed = state["epoch"], state["cursor"], state["consumed"]
        self.order = list(state["order"])
        self.generator.set_state(state["generator"].cpu())
        self.consumed_sha256 = state["consumed_sha256"]


def cartesian_errors(outputs, targets, outdoor, wrapper):
    if not torch.isfinite(outputs).all() or not torch.isfinite(targets).all():
        raise FloatingPointError("Nonfinite output/Cartesian target")
    if outputs.ndim != 4 or targets.ndim != 4 or outdoor.shape != targets.shape:
        raise ValueError("Invalid prediction/target/mask dimensions")
    if not torch.isfinite(outdoor).all() or not ((outdoor == 0) | (outdoor == 1)).all():
        raise ValueError("Outdoor validity must be finite and binary")
    grid = wrapper._grid
    if (wrapper._polar_size != tuple(outputs.shape[-2:])
            or grid.device != outputs.device or grid.dtype != torch.float32
            or grid.is_inference()):
        # Evaluation must not cache inference tensors needed by grid_sample backward.
        with torch.inference_mode(False):
            wrapper._build_grid(*outputs.shape[-2:], outputs.device, torch.float32)
    with torch.autocast(device_type=outputs.device.type, enabled=False):
        predictions = wrapper(outputs.float())
        if predictions.shape != targets.shape or not torch.isfinite(predictions).all():
            raise FloatingPointError("Invalid FP32 reconstruction")
        mask = outdoor.float() * wrapper.circle_mask
        count = mask.sum()
        if not torch.isfinite(count) or count.item() <= 0:
            raise ValueError("Empty/nonfinite outdoor-circle mask")
        error = predictions - targets.float()
        return error, mask, count


def train_update(model, dataset, order, optimizer, scaler, wrapper, device,
                 microbatch=2, accumulation=16, clip=1.0):
    model.eval()
    model.context.train()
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
        error, mask, count = cartesian_errors(outputs, targets, outdoor, wrapper)
        loss = (error.square() * mask).sum() / count
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite Cartesian loss")
        losses.append(loss.item())
        scaler.scale(loss / accumulation).backward()
    scaler.unscale_(optimizer)
    parameters = [p for p in model.parameters() if p.requires_grad]
    gradients = [p.grad for p in parameters if p.grad is not None]
    if not gradients or any(not torch.isfinite(g).all() for g in gradients):
        raise FloatingPointError("Nonfinite/missing context gradients; update not counted")
    if not any(torch.count_nonzero(g).item() for g in gradients):
        raise FloatingPointError("All context gradients are zero")
    norm = torch.nn.utils.clip_grad_norm_(parameters, clip, error_if_nonfinite=True)
    old_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    if scaler.get_scale() < old_scale:
        raise FloatingPointError("AMP skipped update; successful update not counted")
    if any(not torch.isfinite(p).all() for p in parameters):
        raise FloatingPointError("Nonfinite updated context parameters")
    return {"train_cartesian_mse": sum(losses) / len(losses), "gradient_norm": float(norm)}


@torch.inference_mode()
def evaluate(model, loader, wrapper, device):
    model.eval()
    totals = torch.zeros(4, dtype=torch.float64, device=device)
    samples = 0
    for inputs, polar, targets, outdoor in loader:
        if not torch.isfinite(inputs).all() or not torch.isfinite(polar).all():
            raise FloatingPointError("Nonfinite evaluation data")
        inputs, targets, outdoor = inputs.to(device), targets.to(device), outdoor.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            outputs = model(inputs)
        error, mask, _ = cartesian_errors(outputs, targets, outdoor, wrapper)
        error_db = error * 87.0
        totals += torch.stack(((error_db.square() * mask).sum(dtype=torch.float64),
                               (error_db.abs() * mask).sum(dtype=torch.float64),
                               ((error_db.abs() <= 0.5) * mask).sum(dtype=torch.float64),
                               mask.sum(dtype=torch.float64)))
        samples += len(inputs)
    squared, absolute, within, count = totals.cpu().tolist()
    if count <= 0 or samples != len(loader.dataset) or not all(math.isfinite(v) for v in totals.tolist()):
        raise ValueError("Incomplete/nonfinite evaluation coverage")
    return {"rmse_db": math.sqrt(squared / count), "mae_db": absolute / count,
            "within_0_5_db_fraction": within / count, "valid_pixels": int(count),
            "samples": samples, "masked_cartesian_mse": squared / count / 87 ** 2,
            "aggregation": "globally pooled valid outdoor-circle pixels; unclipped predictions"}


@torch.inference_mode()
def inference_timing(model, dataset, wrapper, device, warmup=5, repetitions=20):
    if len(dataset) < 2:
        raise ValueError("Timing requires two evaluation samples")
    inputs = torch.stack([dataset[i][0] for i in range(2)]).to(device)
    model.eval()

    def run():
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            outputs = model(inputs)
        with torch.autocast(device_type=device.type, enabled=False):
            result = wrapper(outputs.float())
        return result

    for _ in range(warmup):
        result = run()
    torch.cuda.synchronize(device)
    durations = []
    for _ in range(repetitions):
        start = time.perf_counter()
        result = run()
        torch.cuda.synchronize(device)
        durations.append(time.perf_counter() - start)
    if not torch.isfinite(result).all():
        raise FloatingPointError("Nonfinite timed inference")
    return {"batch_size": 2, "warmup_excluded": warmup, "repetitions": repetitions,
            "mean_batch_seconds": sum(durations) / len(durations),
            "median_batch_seconds": float(np.median(durations)),
            "scope": "synchronized FP16 model + FP32 Cartesian reconstruction; no data loading/H2D",
            "batch_seconds": durations}


def save_resume(path, model, optimizer, scaler, order, identity, step, history,
                best_state, best_step, training_seconds, wall_seconds):
    payload = {"format_version": 1, "identity": identity, "step": step,
               "model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "scaler": scaler.state_dict(), "order": order.state_dict(),
               "rng": capture_rng(), "history": history, "best_state": best_state,
               "best_step": best_step, "training_seconds": training_seconds,
               "wall_seconds": wall_seconds}
    payload["integrity_sha256"] = checkpoint_integrity(payload)
    atomic_torch_save(payload, path)


def load_resume(path, model, optimizer, scaler, order, identity, steps,
                accumulation=16, microbatch=2):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    integrity = payload.pop("integrity_sha256", None)
    if integrity != checkpoint_integrity(payload):
        raise ValueError("Resume checkpoint state integrity mismatch")
    if payload["format_version"] != 1 or payload["identity"] != identity:
        raise ValueError("Resume architecture/protocol/checkpoint/seed/source mismatch")
    step = payload["step"]
    history = payload["history"]
    if not isinstance(step, int) or not 0 <= step <= steps:
        raise ValueError("Invalid resume successful-update identity")
    if (not history or history[0]["step"] != 0 or history[-1]["step"] != step
            or any(a["step"] >= b["step"] for a, b in zip(history, history[1:]))):
        raise ValueError("Invalid resume selection history")
    selected = min(history, key=lambda row: row["tuning"]["rmse_db"])
    if payload["best_step"] != selected["step"]:
        raise ValueError("Resume tuning selection mismatch")
    if payload["training_seconds"] < 0 or payload["wall_seconds"] < 0:
        raise ValueError("Invalid resume timing")
    order.load_state_dict(payload["order"], step * accumulation * microbatch, microbatch)
    model.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    scaler.load_state_dict(payload["scaler"])
    restore_rng(payload["rng"])
    return payload


def validate_splits(train_dataset, validation_dataset, historical, split_positions):
    def filenames(subset):
        return [subset.dataset.input_filenames[i] for i in subset.indices]

    train_names, names = filenames(train_dataset), filenames(validation_dataset)
    signature = names_hash(names)
    tuning, comparison = split_positions(names)
    tuning_names, comparison_names = [names[i] for i in tuning], [names[i] for i in comparison]
    if signature != SPLIT_SHA256 or signature != historical["reference_split_sha256"]:
        raise ValueError("Historical validation membership/order mismatch")
    if (len(tuning) != 2024 or len(comparison) != 6413
            or tuning_names != historical["tuning_filenames"]
            or comparison_names != historical["holdout_filenames"]
            or historical["tuning_samples"] != len(tuning)
            or historical["holdout_samples"] != len(comparison)):
        raise ValueError("Recomputed tuning/comparison manifests differ from historical protocol")
    if set(train_names) & set(names) or len(set(train_names + names)) != len(train_names + names):
        raise ValueError("Duplicate/overlapping filename memberships")
    return tuning, comparison, {
        "reference_split_sha256": signature,
        "train_filenames": train_names, "train_filenames_sha256": names_hash(train_names),
        "validation_filenames": names,
        "tuning_filenames": tuning_names, "tuning_filenames_sha256": names_hash(tuning_names),
        "comparison_filenames": comparison_names,
        "comparison_filenames_sha256": names_hash(comparison_names)}


def validate_config(config, reference, variant):
    expected_model = copy.deepcopy(reference["model"])
    expected_model["params"]["context_routing"] = variant
    if variant == "transformer_only":
        expected_model["params"]["multiscale_context"] = "none"
    if config["model"] != expected_model or config["data"] != reference["data"]:
        raise ValueError(f"{variant}: changed architecture/data config")
    required = {"seed": 42, "device": "cuda", "batch_size": 2, "grad_accum_steps": 16,
                "optimizer": "adamw", "lr": 1e-5, "weight_decay": 5e-5,
                "val_split": reference["training"]["val_split"], "precision": "amp_fp16",
                "grad_clip_norm": 1.0, "loss": {"polar_weight": 0.0, "cartesian_weight": 1.0},
                "lr_schedule": "constant", "max_optimizer_steps": 1000,
                "validation_interval_steps": 250}
    if any(config["training"].get(k) != v for k, v in required.items()):
        raise ValueError(f"{variant}: changed matched screening training settings")


def main(args):
    if os.name != "posix":
        raise RuntimeError("Run under WSL Linux: CUDA and fcntl exclusive lock are required")
    import fcntl

    smoke = args.smoke or (args.steps, args.interval, args.eval_limit) != (1000, 250, None)
    if args.smoke and (args.steps, args.interval, args.eval_limit) == (1000, 250, None):
        args.steps, args.interval, args.eval_limit = 2, 1, 4
    if not 1 <= args.steps <= 1000 or not 1 <= args.interval <= args.steps:
        raise ValueError("Budget must be 1..1000 and interval 1..steps")
    if args.eval_limit is not None and args.eval_limit < 2:
        raise ValueError("Evaluation limit must be at least 2")
    output = Path(args.output).resolve()
    if smoke:
        output = output.with_name(output.name + f"-smoke-s{args.steps}-i{args.interval}-n{args.eval_limit}")
    checkpoint = Path(args.checkpoint).resolve()
    reference_dir = Path(args.reference_dir).resolve()
    source_dir = Path(args.source_dir).resolve()
    if any(output == p or p in output.parents for p in (reference_dir, source_dir)):
        raise ValueError("Output must not overwrite historical reference/source")
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    started = time.perf_counter()
    try:
        if file_hash(checkpoint) != CHECKPOINT_SHA256:
            raise ValueError("Untouched selected reference checkpoint hash mismatch")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Exactly one CUDA-visible GPU is required")
        write_json(output / "status.json", {"phase": "validating", "pid": os.getpid()})
        historical_path = reference_dir / "protocol.json"
        historical = json.loads(historical_path.read_text())
        reference_config_path = reference_dir / "cartesian_only" / "config.json"
        reference = json.loads(reference_config_path.read_text())
        if historical["trials"] != {"cartesian_only": {"polar_weight": 0.0, "cartesian_weight": 1.0}}:
            raise ValueError("Unexpected historical Cartesian-only objective")
        config_module, data_module, geometry, model_module, prior, architecture = (
            load_implementations(source_dir, historical))
        configs = {}
        for variant in VARIANTS:
            path = ROOT / "configs" / f"polar-aspp-ablation-{variant.replace('_', '-')}.json"
            value = json.loads(path.read_text())
            validate_config(value, reference, variant)
            configs[variant] = value
        seed_everything(42)
        # Explicit deterministic execution; grid_sample backward has no deterministic
        # CUDA implementation, so it is recorded rather than falsely promised.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        device = torch.device("cuda")
        data_config = config_module.Config(**copy.deepcopy(configs["parallel"]))
        data_config.set("training.num_workers", 0)
        train_loader, full_loader = data_module.get_dataloaders(data_config)
        train_dataset, validation = train_loader.dataset, full_loader.dataset
        if not isinstance(train_dataset, Subset) or not isinstance(validation, Subset):
            raise ValueError("Expected historical direct Subset dataset membership")
        transform = validation.dataset.transform
        if ([type(t).__name__ for t in transform.transforms] != ["Resize", "ToTensor"]
                or train_dataset.dataset is not validation.dataset):
            raise ValueError("Dataset must use deterministic Resize/ToTensor only")
        tuning, comparison, splits = validate_splits(train_dataset, validation, historical,
                                                     prior.split_positions)
        del train_loader, full_loader

        def loader(positions):
            if args.eval_limit:
                positions = positions[:args.eval_limit]
            return DataLoader(Subset(validation, positions), batch_size=2, shuffle=False,
                              num_workers=0, generator=torch.Generator().manual_seed(42))

        tuning_loader, comparison_loader = loader(tuning), loader(comparison)
        protocol = {
            "format_version": 1, "mode": "smoke" if smoke else "bounded_screen",
            "seed": 42, "steps": args.steps, "interval": args.interval, "eval_limit": args.eval_limit,
            "variants": args.only, "configs": configs, "splits": splits,
            "evaluated_tuning_filenames": splits["tuning_filenames"][:len(tuning_loader.dataset)],
            "evaluated_comparison_filenames": splits["comparison_filenames"][:len(comparison_loader.dataset)],
            "checkpoint": str(checkpoint), "checkpoint_sha256": CHECKPOINT_SHA256,
            "historical_protocol_sha256": file_hash(historical_path),
            "historical_config_sha256": file_hash(reference_config_path),
            "architecture": architecture, "runner_sha256": file_hash(__file__),
            "config_file_sha256": {v: file_hash(ROOT / "configs" /
                f"polar-aspp-ablation-{v.replace('_', '-')}.json") for v in VARIANTS},
            "selection": "Minimum tuning pooled RMSE; strict improvement; earliest tie; step-0 baseline eligible",
            "optimizer": {"name": "AdamW", "lr": 1e-5, "weight_decay": 5e-5,
                          "microbatch": 2, "accumulation": 16, "clip": 1.0, "schedule": "constant"},
            "scaler": {"init_scale": 1024.0, "growth_interval": 2000,
                       "nonfinite_policy": "fail explicitly; never count skipped AMP updates"},
            "runtime": {"torch": str(torch.__version__), "cuda": torch.version.cuda,
                        "cudnn": torch.backends.cudnn.version(), "gpu": torch.cuda.get_device_name(0),
                        "python": sys.version, "tf32": False, "cudnn_benchmark": False,
                        "deterministic_algorithms_warn_only": True,
                        "determinism_limitation": "FP32 CUDA grid_sample backward can be nondeterministic",
                        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"]},
            "caveat": CAVEAT,
        }
        path = output / "protocol.json"
        if path.exists() and json.loads(path.read_text()) != protocol:
            raise ValueError("Existing experiment protocol/seed/source/runtime mismatch")
        if not path.exists() and any(output.glob("*/last.pt")):
            raise ValueError("Orphan resume checkpoint without protocol")
        write_json(path, protocol)
        reference_state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        reference_model = model_module.PolarHybridUNet(config_module.Config(**reference))
        reference_model.load_state_dict(reference_state, strict=True)
        del reference_model
        wrapper = geometry.DifferentiablePolarToCartesian((256, 256)).to(device)
        matched = {}
        results = {}
        for variant in args.only:
            directory = output / variant
            directory.mkdir(exist_ok=True)
            seed_everything(42)
            config = config_module.Config(**copy.deepcopy(configs[variant]))
            model, initialization = build_initialized_model(model_module, config, reference_state)
            if matched.get("transformer") not in (None, initialization["transformer_sha256"]):
                raise ValueError("Transformer initializations not matched")
            matched["transformer"] = initialization["transformer_sha256"]
            if initialization["aspp_sha256"]:
                if matched.get("aspp") not in (None, initialization["aspp_sha256"]):
                    raise ValueError("ASPP initializations not matched")
                matched["aspp"] = initialization["aspp_sha256"]
            manifest_path = directory / "initialization.json"
            if manifest_path.exists() and json.loads(manifest_path.read_text()) != initialization:
                raise ValueError("Resume scratch initialization manifest mismatch")
            write_json(manifest_path, initialization)
            write_json(directory / "config.json", config.as_dict())
            model.to(device)
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                         lr=1e-5, weight_decay=5e-5)
            scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, growth_interval=2000)
            order = TrainingOrder(len(train_dataset), 42)
            identity = {"protocol_sha256": fingerprint(protocol), "variant": variant,
                        "initialization_sha256": fingerprint(initialization)}
            latest, best_path = directory / "last.pt", directory / "best.pth"
            run_started = time.perf_counter()
            wall_before, training_seconds = 0.0, 0.0
            if latest.exists():
                saved = load_resume(latest, model, optimizer, scaler, order, identity, args.steps)
                step, history, best_step = saved["step"], saved["history"], saved["best_step"]
                best_state = saved["best_state"]
                training_seconds, wall_before = saved["training_seconds"], saved["wall_seconds"]
                verify_frozen(model, reference_state)
                atomic_torch_save(best_state, best_path)
                del saved
            else:
                if best_path.exists():
                    raise ValueError("Orphan best checkpoint without resumable state")
                step, best_step = 0, 0
                baseline = evaluate(model, tuning_loader, wrapper, device)
                history = [{"step": 0, "tuning": baseline}]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                atomic_torch_save(best_state, best_path)
                save_resume(latest, model, optimizer, scaler, order, identity, step, history,
                            best_state, best_step, training_seconds, time.perf_counter() - run_started)
            best = min(row["tuning"]["rmse_db"] for row in history)
            block = []
            while step < args.steps:
                write_json(output / "status.json", {"phase": "training", "variant": variant,
                           "step": step, "budget": args.steps, "pid": os.getpid(),
                           "updated_at": time.time()})
                torch.cuda.synchronize(device)
                update_started = time.perf_counter()
                details = train_update(model, train_dataset, order, optimizer, scaler, wrapper, device)
                torch.cuda.synchronize(device)
                seconds = time.perf_counter() - update_started
                training_seconds += seconds
                step += 1
                block.append({"step": step, "seconds": seconds, **details})
                if step % args.interval == 0 or step == args.steps:
                    metrics = evaluate(model, tuning_loader, wrapper, device)
                    if metrics["rmse_db"] < best:
                        best, best_step = metrics["rmse_db"], step
                        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                        atomic_torch_save(best_state, best_path)
                    history.append({"step": step, "tuning": metrics, "updates": block,
                                    "training_seconds": training_seconds,
                                    "consumed_order_sha256": order.consumed_sha256})
                    block = []
                    verify_frozen(model, reference_state)
                    save_resume(latest, model, optimizer, scaler, order, identity, step, history,
                                best_state, best_step, training_seconds,
                                wall_before + time.perf_counter() - run_started)
                    write_json(directory / "curves.json", history)
                    print(f"{variant}: {step}/{args.steps}; tuning RMSE {metrics['rmse_db']:.6f} dB",
                          flush=True)
            model.load_state_dict(best_state, strict=True)
            verify_frozen(model, reference_state)
            selected_tuning = evaluate(model, tuning_loader, wrapper, device)
            if not math.isclose(selected_tuning["rmse_db"], best, rel_tol=1e-6, abs_tol=1e-8):
                raise ValueError("Selected tuning score does not reproduce selection history")
            selected_comparison = evaluate(model, comparison_loader, wrapper, device)
            timing = inference_timing(model, comparison_loader.dataset, wrapper, device)
            result = {
                "status": "complete", "mode": protocol["mode"], "variant": variant,
                "successful_updates": step, "best_step": best_step, "tuning": selected_tuning,
                "comparison": selected_comparison, "history": history,
                "training_seconds": training_seconds,
                "training_seconds_per_update": training_seconds / step,
                "wall_seconds": wall_before + time.perf_counter() - run_started,
                "inference_timing": timing, "parameters": initialization["parameters"],
                "trainable_parameters": initialization["trainable_parameters"],
                "frozen_invariance_verified": True, "backbone_sha256": initialization["backbone_sha256"],
                "last_sha256": file_hash(latest), "best_sha256": file_hash(best_path),
                "selected_state_sha256": state_hash(best_state), "identity": identity,
                "consumed_samples": order.consumed, "consumed_order_sha256": order.consumed_sha256,
                "caveat": CAVEAT,
            }
            write_json(directory / "result.json", result)
            results[variant] = result
            del model, optimizer, scaler, best_state
            torch.cuda.empty_cache()
        if len({result["consumed_order_sha256"] for result in results.values()}) != 1:
            raise ValueError("Variants consumed different training batch orders")
        seed_everything(42)
        reference_model = model_module.PolarHybridUNet(config_module.Config(**reference)).to(device)
        reference_model.load_state_dict(reference_state, strict=True)
        untouched = {
            "identity": "untouched selected update-4750 checkpoint; NOT scratch parallel control",
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "tuning": evaluate(reference_model, tuning_loader, wrapper, device),
            "comparison": evaluate(reference_model, comparison_loader, wrapper, device),
            "parameters": sum(p.numel() for p in reference_model.parameters()),
            "inference_timing": inference_timing(reference_model, comparison_loader.dataset, wrapper, device),
            "caveat": CAVEAT,
        }
        if file_hash(checkpoint) != CHECKPOINT_SHA256:
            raise ValueError("Untouched reference checkpoint changed during experiment")
        write_json(output / "reference.json", untouched)
        write_json(output / "summary.json", {"status": "complete", "mode": protocol["mode"],
                   "results": results, "untouched_reference": untouched,
                   "matched_initialization": matched, "wall_seconds": time.perf_counter() - started,
                   "reference_hash_verified_before_and_after": True, "caveat": CAVEAT})
        write_json(output / "status.json", {"phase": "complete", "updated_at": time.time()})
    except BaseException as error:
        unchanged = checkpoint.exists() and file_hash(checkpoint) == CHECKPOINT_SHA256
        write_json(output / "status.json", {"phase": "failed", "error_type": type(error).__name__,
                   "error": str(error), "reference_hash_unchanged": unchanged,
                   "updated_at": time.time(), "pid": os.getpid()})
        raise
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", default=DEFAULT_SOURCE)
    parser.add_argument("--reference-dir", default=DEFAULT_REFERENCE)
    parser.add_argument("--checkpoint", default=DEFAULT_REFERENCE + "/cartesian_only/best.pth")
    parser.add_argument("--output", default="output/polar-aspp-ablation-20261106-seed42")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--interval", type=int, default=250)
    parser.add_argument("--eval-limit", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--only", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    args = parser.parse_args(argv)
    if len(set(args.only)) != len(args.only):
        parser.error("Duplicate variant")
    return args


if __name__ == "__main__":
    main(parse_args())
