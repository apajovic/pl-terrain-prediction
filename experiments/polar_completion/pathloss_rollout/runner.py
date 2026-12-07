"""Preflight-gated matched seed-42 pilots, resumable training and frozen evaluation."""

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import platform
import random
import shutil
import time

import torch
from torch.utils.data import DataLoader, Subset

from .. import cli
from ..data import CompletionDataset
from ..objective import CartesianMetrics, completion_loss
from ..run_improvements import mirror_directory, verify_baseline
from .data import RolloutDataset
from .model import PolarBandNet


CODE = Path(__file__).resolve().parent
SUITE = cli.EXPERIMENT / "artifacts" / "pathloss-rollout-v1-suite"


def loss_for(prediction, batch, geometry, settings):
    # The existing objective's known-region mask is channel 2; terrain-only has none.
    objective_batch = {**batch, "inputs": torch.zeros_like(batch["inputs"][:, :3])}
    return completion_loss(prediction.float(), objective_batch, geometry, settings)


def source_for(config, manifest, split, side=128):
    return RolloutDataset(manifest["splits"][split], config["data"], side)


def snapshot(directory, config):
    paths = [*CODE.glob("*.py"), *(cli.EXPERIMENT / name for name in
              ("cli.py", "data.py", "geometry.py", "model.py", "objective.py", "run_improvements.py")),
             cli.DEFAULT_CONFIG, cli.ROOT / "src" / "python" / "models" / "polar_transunet.py"]
    signatures = {str(path.relative_to(cli.ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in paths}
    manifest_path = directory / "source_manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != signatures:
            raise ValueError(f"Source changed for existing run: {directory}")
        if json.loads((directory / "training_config.json").read_text()) != config:
            raise ValueError("Existing run configuration changed")
        return
    for path in paths:
        target = directory / "source" / path.relative_to(cli.ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    cli.write_json(manifest_path, signatures)
    cli.write_json(directory / "training_config.json", config)


@torch.inference_mode()
def evaluate(model, source, config, detailed=False):
    model.eval()
    geometry = source.geometry
    radius = geometry.cart_radius.cuda()[None]
    if geometry.side == 128:
        regions = {"in_extent": (32, 64), "full_disk": (0, 64)}
    else:
        regions = {"beyond_extent": (64, 128), "fourfold": (32, 128), "full_disk": (0, 128)}
    metrics = {name: CartesianMetrics(geometry, lo, 87.0) for name, (lo, _) in regions.items()}
    groups = {name: {} for name in regions}
    mae = {name: 0.0 for name in regions}
    histograms = {name: torch.zeros(4000, device="cuda", dtype=torch.float64) for name in regions}
    samples, started = 0, time.monotonic()
    for batch in cli.make_loader(source, config):
        batch = cli.to_device(batch, "cuda")
        prediction = geometry.to_cartesian(model(batch["inputs"]).float())
        error = prediction - batch["cart_target"]
        for name, (lo, hi) in regions.items():
            mask = batch["cart_mask"] * (radius >= lo) * (radius < hi)
            metrics[name].add("network", prediction, batch["cart_target"], mask)
            if detailed:
                abs_db = error.abs() * 87
                selected = abs_db[mask.bool()]
                if (selected >= 200).any():
                    raise FloatingPointError("Absolute error exceeds declared 200 dB diagnostic histogram")
                mae[name] += selected.sum(dtype=torch.float64).item()
                bins = (selected / 0.05).long()
                histograms[name] += torch.bincount(bins, minlength=4000)
                squared = (error.square() * mask).sum((1, 2, 3), dtype=torch.float64).tolist()
                counts = mask.sum((1, 2, 3)).tolist()
                for filename, sse, count in zip(batch["name"], squared, counts):
                    group = filename.split("_", 1)[0]
                    accumulator = groups[name].setdefault(group, [0.0, 0])
                    accumulator[0] += sse
                    accumulator[1] += int(count)
        samples += len(batch["name"])
    result = {"samples": samples, "seconds": time.monotonic() - started,
              "regions": {name: metric.result()["network"] for name, metric in metrics.items()}}
    if detailed:
        for name, values in result["regions"].items():
            count = values["annulus"]["valid_pixels"]
            cumulative = histograms[name].cumsum(0)
            values["annulus"]["mae_db"] = mae[name] / count
            for percentile in (90, 95):
                index = torch.searchsorted(cumulative, cumulative.new_tensor(count * percentile / 100)).item()
                values["annulus"][f"p{percentile}_absolute_error_db_approx"] = (index + 0.5) * 0.05
            values["percentile_bin_width_db"] = 0.05
        result["terrain_group_sse_count"] = groups
    return result


def preflight(configs, manifest):
    device = "cuda"
    rows = []
    # A fixed eight-terrain TRAIN subset tests learnability, not transfer accuracy.
    names, seen = [], set()
    for name in manifest["splits"]["train"]:
        group = name.split("_", 1)[0]
        if group not in seen:
            names.append(name)
            seen.add(group)
        if len(names) == 8:
            break
    for config in configs:
        torch.manual_seed(42)
        model = PolarBandNet(**config["model"]).cuda()
        for side in (128, 256):
            source = source_for(config, manifest, "train", side)
            batch = cli.to_device(next(iter(DataLoader(Subset(source, range(16)), batch_size=16))), device)
            with torch.autocast("cuda", dtype=torch.float16):
                prediction = model(batch["inputs"])
            loss, _ = loss_for(prediction, batch, source.geometry, config["loss"])
            loss.backward()
            if not torch.isfinite(loss) or not all(p.grad is not None and torch.isfinite(p.grad).all()
                                                  for p in model.parameters()):
                raise FloatingPointError("CUDA full-batch backward preflight failed")
            model.zero_grad(set_to_none=True)
            legacy_data = {**config["data"], "conditioning": "oracle"}
            legacy = CompletionDataset(source.names[:1], legacy_data, side // 2, side)[0]
            new = source[0]
            assert torch.equal(legacy["cart_target"], new["cart_target"])
            assert torch.equal(legacy["polar_target"], new["polar_target"])
            assert torch.equal(new["cart_mask"] * (source.geometry.cart_radius >= side // 4), legacy["cart_mask"])
            if config["model"]["multi_shot"]:
                with torch.no_grad():
                    test_inputs = batch["inputs"][:1]
                    full = model(test_inputs)
                    first, state = model.rollout(test_inputs, stop_row=side // 4)
                    second, _ = model.rollout(test_inputs, state)
                    difference = (torch.cat((first, second), 2) - full[:, :, :-1]).abs().max().item()
                    if difference > 1e-6:
                        raise ValueError("Interrupted rollout is not equivalent to continuous inference")
        source = RolloutDataset(names, config["data"], 128)
        batch = cli.to_device(next(iter(DataLoader(source, batch_size=8))), device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        model.train()

        def score():
            with torch.no_grad():
                loss, cart = loss_for(model(batch["inputs"]), batch, source.geometry, config["loss"])
                rmse = (((cart - batch["cart_target"]).square() * batch["cart_mask"]).sum()
                        / batch["cart_mask"].sum()).sqrt().item() * 87
            return loss.item(), rmse

        initial_loss, initial_db = score()
        for step in range(200):
            optimizer.zero_grad(set_to_none=True)
            loss, _ = loss_for(model(batch["inputs"]), batch, source.geometry, config["loss"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            if (step + 1) % 50 == 0:
                print(json.dumps({"event": "preflight_learning", "run": config["run_name"],
                                  "step": step + 1, "loss": loss.item()}), flush=True)
        final_loss, final_db = score()
        passed = final_loss < initial_loss * 0.75 and final_db < initial_db * 0.8 and final_db < 10
        row = {"run": config["run_name"], "parameters": sum(p.numel() for p in model.parameters()),
               "train_subset": names, "initial_loss": initial_loss, "final_loss": final_loss,
               "initial_rmse_db": initial_db, "final_rmse_db": final_db, "passed": passed,
               "preflight_steps": 200, "full_training_restarts_from_seed": True}
        rows.append(row)
        cli.write_json(SUITE / "preflight.json", {"models": rows, "status": "running"})
        if not passed:
            raise RuntimeError(f"Insufficient training-only learning signal: {row}")
        del model, optimizer, batch
    if rows[0]["parameters"] != rows[1]["parameters"]:
        raise ValueError("Model parameter budgets differ")
    report = {"status": "passed", "models": rows,
              "gate": "Both: loss down >=25%, RMSE down >=20%, final training-subset RMSE <10 dB",
              "interpretation": "Learnability/correctness only, not evidence of transfer superiority"}
    cli.write_json(SUITE / "preflight.json", report)
    return report


def train(config, manifest, mirror):
    directory = cli.run_dir(config)
    result_path = directory / "training_result.json"
    if result_path.exists():
        result = json.loads(result_path.read_text())
        if result["status"] == "converged":
            return result
        raise RuntimeError("An existing run exhausted its guard; inspect it before continuing")
    settings = config["training"]
    random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    model = PolarBandNet(**config["model"]).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    scaler = torch.amp.GradScaler("cuda")
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=settings["plateau_factor"], patience=settings["plateau_patience"],
        threshold=settings["early_stopping_min_delta"], threshold_mode="abs", min_lr=settings["minimum_learning_rate"])
    convergence = cli.ValidationConvergence(settings["minimum_epochs"], settings["early_stopping_patience"],
                                            settings["early_stopping_min_delta"])
    source = source_for(config, manifest, "train")
    validation = source_for(config, manifest, "validation")
    history, best, updates, skipped, start = [], math.inf, 0, 0, 0
    last = directory / "last.pt"
    if last.exists():
        checkpoint = torch.load(last, map_location="cuda", weights_only=True)
        if checkpoint["config"] != config or checkpoint["manifest"] != manifest:
            raise ValueError("Resume config/split mismatch")
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        convergence.load_state_dict(checkpoint["convergence"])
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        torch.cuda.set_rng_state_all([rng.cpu() for rng in checkpoint["cuda_rng"]])
        history, best = checkpoint["history"], checkpoint["best"]
        updates, skipped, start = checkpoint["updates"], checkpoint["skipped"], checkpoint["epoch"] + 1
    for epoch in range(start, settings["epochs"]):
        started = time.monotonic()
        model.train()
        if epoch < settings["warmup_epochs"]:
            for group in optimizer.param_groups:
                group["lr"] = settings["learning_rate"] * (epoch + 1) / settings["warmup_epochs"]
        lr = optimizer.param_groups[0]["lr"]
        total_loss, samples, consecutive_skips = 0.0, 0, 0
        for index, batch in enumerate(cli.make_loader(source, config, shuffle=True, seed=settings["seed"] + epoch)):
            batch = cli.to_device(batch, "cuda")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                prediction = model(batch["inputs"])
            loss, _ = loss_for(prediction, batch, source.geometry, config["loss"])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"])
            previous = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < previous:
                skipped += 1
                consecutive_skips += 1
                print(json.dumps({"event": "amp_overflow_update_skipped", "run": config["run_name"],
                                  "epoch": epoch + 1, "batch": index + 1, "scale": scaler.get_scale()}), flush=True)
                if consecutive_skips >= 16:
                    raise FloatingPointError("Sixteen consecutive AMP overflows")
                continue
            consecutive_skips = 0
            updates += 1
            total_loss += loss.item() * len(batch["name"])
            samples += len(batch["name"])
            if (index + 1) % 100 == 0:
                progress = {"run": config["run_name"], "epoch": epoch + 1, "batch": index + 1,
                            "train_loss": total_loss / samples, "updates": updates,
                            "elapsed_seconds": time.monotonic() - started}
                cli.write_json(directory / "progress.json", progress)
                print(json.dumps(progress), flush=True)
        if samples == 0:
            raise FloatingPointError("No successful optimizer updates")
        scores = evaluate(model, validation, config)
        score = scores["regions"]["in_extent"]["annulus"]["rmse_normalized"]
        if epoch + 1 >= settings["warmup_epochs"]:
            scheduler.step(score)
        stop = convergence.update(epoch + 1, score)
        row = {"epoch": epoch + 1, "lr": lr, "train_loss": total_loss / samples,
               "validation": scores, "epoch_seconds": time.monotonic() - started,
               "updates": updates, "skipped": skipped, "stale_epochs": convergence.stale_epochs}
        history.append(row)
        payload = {"config": config, "manifest": manifest, "model": model.state_dict(), "epoch": epoch}
        if score < best:
            best = score
            cli.save_checkpoint(directory / "best.pt", {**payload, "validation_rmse": score})
        cli.save_checkpoint(last, {**payload, "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                                  "scheduler": scheduler.state_dict(), "convergence": convergence.state_dict(),
                                  "history": history, "best": best, "updates": updates, "skipped": skipped,
                                  "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()})
        cli.write_json(directory / "history.json", history)
        mirror_directory(directory, mirror)
        print(json.dumps({"event": "epoch_complete", "run": config["run_name"], "epoch": epoch + 1,
                          "validation_rmse_db": score * 87, "seconds": row["epoch_seconds"],
                          "stale_epochs": convergence.stale_epochs}), flush=True)
        if stop:
            break
    result = {"status": "converged" if stop else "guard_exhausted", "epochs": len(history),
              "best_validation_rmse": best, "successful_updates": updates, "skipped_updates": skipped}
    cli.write_json(result_path, result)
    mirror_directory(directory, mirror)
    if not stop:
        raise RuntimeError("Epoch guard reached without convergence")
    return result


def paired_bootstrap(control, candidate):
    import numpy as np
    left = control["terrain_group_sse_count"]["beyond_extent"]
    right = candidate["terrain_group_sse_count"]["beyond_extent"]
    if set(left) != set(right):
        raise ValueError("Paired comparison terrain groups differ")
    groups = sorted(left)
    a, b = np.array([left[g] for g in groups]), np.array([right[g] for g in groups])
    if not np.array_equal(a[:, 1], b[:, 1]):
        raise ValueError("Paired comparison scoring masks differ")
    samples = np.random.default_rng(42).integers(0, len(groups), (2000, len(groups)))
    aa, bb = a[samples].sum(1), b[samples].sum(1)
    delta = (np.sqrt(bb[:, 0] / bb[:, 1]) - np.sqrt(aa[:, 0] / aa[:, 1])) * 87
    return {"terrain_groups": len(groups), "replicates": 2000, "seed": 42,
            "candidate_minus_control_rmse_db_ci95": np.quantile(delta, [0.025, 0.975]).tolist(),
            "note": "Within-seed terrain uncertainty, not variation across training seeds"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror-root")
    args = parser.parse_args(argv)
    mirror = None
    if args.mirror_root:
        windows = PureWindowsPath(args.mirror_root)
        mirror = Path("/mnt") / windows.drive[0].lower() / Path(*windows.parts[1:]) if os.name != "nt" else Path(args.mirror_root)
        if mirror.name != "polar_completion" or not mirror.is_dir():
            raise ValueError("Mirror destination must be the existing polar_completion workstream")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the authorized pilots")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    verify_baseline()
    base = cli.load_config(cli.DEFAULT_CONFIG)
    manifest = cli.inventory(base)
    configs = []
    for name, multi in (("oneshot", False), ("multishot", True)):
        config = copy.deepcopy(base)
        config.update(run_name=f"pathloss-rollout-v1-{name}-seed42", model={"multi_shot": multi, "width": 64, "core": 8, "halo": 4})
        config["data"].update(conditioning="terrain_only", db_scale=87.0)
        config["protocol"] = {"training_outer_side": 128, "selection_annulus": [32, 64],
                              "target": "unchanged PNG/255", "teacher_forcing": False,
                              "historical_holdout_previously_inspected": True}
        configs.append(config)
        directory = cli.run_dir(config)
        directory.mkdir(parents=True, exist_ok=True)
        snapshot(directory, config)
        cli.write_json(directory / "split.json", manifest)
    runtime = {"python": platform.python_version(), "torch": str(torch.__version__), "cuda": torch.version.cuda,
               "gpu": torch.cuda.get_device_name(), "source": str(CODE)}
    cli.write_json(SUITE / "runtime.json", runtime)
    status = {"status": "preflight", "completed": [], "started_at": time.time()}

    def save():
        cli.write_json(SUITE / "status.json", status)
        mirror_directory(SUITE, mirror)

    save()
    try:
        report_path = SUITE / "preflight.json"
        report = json.loads(report_path.read_text()) if report_path.exists() else None
        if not report or report["status"] != "passed":
            report = preflight(configs, manifest)
        print(json.dumps({"event": "preflight_passed", "report": report}), flush=True)
        save()
        # Train BOTH before revealing any longer-range test score.
        for config in configs:
            status.update(status="training", active_run=config["run_name"])
            save()
            train(config, manifest, mirror)
            status["completed"].append(config["run_name"])
            save()
        results = []
        for config in configs:
            status.update(status="evaluating", active_run=config["run_name"])
            save()
            directory = cli.run_dir(config)
            report_path = directory / "evaluation.json"
            if report_path.exists():
                result = json.loads(report_path.read_text())
                if result["checkpoint_sha256"] != hashlib.sha256((directory / "best.pt").read_bytes()).hexdigest():
                    raise ValueError("Saved evaluation checkpoint changed")
            else:
                checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
                model = PolarBandNet(**config["model"]).cuda()
                model.load_state_dict(checkpoint["model"], strict=True)
                result = {"run": config["run_name"], "checkpoint_sha256": hashlib.sha256((directory / "best.pt").read_bytes()).hexdigest(),
                          "best_epoch": checkpoint["epoch"] + 1, "pair_sha256": manifest["pair_sha256"],
                          "conditioning": "terrain_only", "test_set_note": "Previously inspected historical holdout",
                          "in_extent": evaluate(model, source_for(config, manifest, "test", 128), config, True),
                          "transfer": evaluate(model, source_for(config, manifest, "test", 256), config, True)}
                cli.write_json(report_path, result)
                del model
            results.append(result)
            mirror_directory(directory, mirror)
        comparison = {"runs": [{"run": result["run"], "best_epoch": result["best_epoch"],
                                "in_extent": result["in_extent"]["regions"],
                                "transfer": result["transfer"]["regions"]} for result in results],
                      "paired_bootstrap": paired_bootstrap(results[0]["transfer"], results[1]["transfer"])}
        cli.write_json(SUITE / "comparison.json", comparison)
        verify_baseline()
        status.update(status="complete", active_run=None, finished_at=time.time())
        save()
        print(json.dumps({"event": "suite_complete", "comparison": comparison}), flush=True)
    except (OSError, RuntimeError, ValueError, AssertionError) as error:
        status.update(status="failed", error=str(error))
        save()
        raise


if __name__ == "__main__":
    main()
