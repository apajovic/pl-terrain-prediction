"""Equal-update causal mixer pilots followed by validation-selected convergence."""

import copy
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import random
import shutil
import time

import torch
from torch.utils.data import DataLoader

from .. import cli
from ..pathloss_rollout.runner import paired_bootstrap
from ..pathloss_rollout_v2.data import LocalDataset
from ..pathloss_rollout_v2.engine import evaluate, loss_for
from ..run_improvements import mirror_directory, verify_baseline
from .model import CausalBandNet


SUITE = cli.EXPERIMENT / "artifacts" / "causal-mixer-v2-suite-seed42"
PILOT_UPDATES = 1000
VALIDATION_INTERVAL = 2000
MIN_UPDATES = 20000
MAX_UPDATES = 100000
PATIENCE = 10
MIN_DELTA = 0.0001


def make_config(base, kind):
    config = copy.deepcopy(base)
    config.update(run_name=f"causal-mixer-v2-{kind}-seed42", model={"mixer": kind, "width": 64, "core": 8, "context_halo": 12})
    config["data"].update(conditioning="terrain_only", db_scale=87.0)
    config["training"].update(batch_size=2, gradient_accumulation=8, precision="amp_bf16")
    config["protocol"] = {"target": "unchanged PNG/255", "train_side": 128, "selection_side": 256,
                          "selection_annulus": [64, 128], "pilot_updates": PILOT_UPDATES,
                          "validation_interval": VALIDATION_INTERVAL, "minimum_updates": MIN_UPDATES,
                          "maximum_updates_guard": MAX_UPDATES, "patience": PATIENCE,
                          "minimum_delta_normalized_rmse": MIN_DELTA, "warmup_updates": 200,
                          "feedback": "none in both arms", "effective_batch_size": 16,
                          "selection_note": "Beyond-training-extent validation is used for architecture and checkpoint selection",
                          "historical_holdout_previously_inspected": True}
    return config


def snapshot(config, manifest):
    directory = cli.run_dir(config)
    root = Path(__file__).parent
    paths = [*root.glob("*.py"), cli.EXPERIMENT / "pathloss_rollout_v2" / "model.py",
             cli.EXPERIMENT / "pathloss_rollout_v2" / "data.py", cli.EXPERIMENT / "pathloss_rollout_v2" / "engine.py",
             cli.EXPERIMENT / "pathloss_rollout" / "model.py", cli.EXPERIMENT / "pathloss_rollout" / "data.py",
             cli.EXPERIMENT / "pathloss_rollout" / "runner.py",
             *(cli.EXPERIMENT / name for name in ("cli.py", "data.py", "geometry.py", "model.py", "objective.py", "run_improvements.py")),
             cli.ROOT / "src" / "python" / "models" / "polar_transunet.py"]
    signatures = {str(path.relative_to(cli.ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    signature_path = directory / "source_manifest.json"
    if signature_path.exists():
        if json.loads(signature_path.read_text()) != signatures:
            raise ValueError(f"Source changed for existing run: {directory}")
        if json.loads((directory / "training_config.json").read_text()) != config:
            raise ValueError("Training configuration changed")
        if json.loads((directory / "split.json").read_text()) != manifest:
            raise ValueError("Split changed")
        return
    for path in paths:
        target = directory / "source" / path.relative_to(cli.ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    cli.write_json(signature_path, signatures)
    cli.write_json(directory / "training_config.json", config)
    cli.write_json(directory / "split.json", manifest)


def source(config, manifest, split, side):
    return LocalDataset(manifest["splits"][split], config["data"], side)


def pilot_preflight(configs, manifest):
    names, groups = [], set()
    for name in manifest["splits"]["train"]:
        group = name.split("_", 1)[0]
        if group not in groups:
            names.append(name)
            groups.add(group)
        if len(names) == 8:
            break
    rows = []
    for config in configs:
        torch.manual_seed(42)
        model = CausalBandNet(**config["model"]).cuda()
        peak = {}
        for side in (128, 256):
            item = LocalDataset(names[:2], config["data"], side)
            batch = cli.to_device(next(iter(DataLoader(item, batch_size=2))), "cuda")
            torch.cuda.reset_peak_memory_stats()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = model(batch["inputs"])
            loss, _ = loss_for(prediction, batch, item.geometry, config["loss"])
            loss.backward()
            if not torch.isfinite(loss) or not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError(f"Nonfinite full-size backward: {config['run_name']}")
            peak[str(side)] = torch.cuda.max_memory_allocated()
            model.zero_grad(set_to_none=True)
            del batch, prediction, loss
        data = LocalDataset(names, config["data"], 128)
        batch = cli.to_device(next(iter(DataLoader(data, batch_size=8))), "cuda")
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

        def score():
            with torch.no_grad():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    prediction = model(batch["inputs"])
                loss, cart = loss_for(prediction, batch, data.geometry, config["loss"])
                rmse = (((cart - batch["cart_target"]).square() * batch["cart_mask"]).sum() / batch["cart_mask"].sum()).sqrt().item() * 87
            return loss.item(), rmse

        initial_loss, initial_db = score()
        for step in range(200):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = model(batch["inputs"])
            loss, _ = loss_for(prediction, batch, data.geometry, config["loss"])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite learnability loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            if (step + 1) % 50 == 0:
                print(json.dumps({"event": "learning_gate", "run": config["run_name"], "step": step + 1, "loss": loss.item()}), flush=True)
        final_loss, final_db = score()
        passed = final_loss < initial_loss * .75 and final_db < initial_db * .8 and final_db < 10
        rows.append({"run": config["run_name"], "parameters": sum(p.numel() for p in model.parameters()),
                     "initial_loss": initial_loss, "final_loss": final_loss, "initial_rmse_db": initial_db,
                     "final_rmse_db": final_db, "training_names": names, "peak_allocated_bytes": peak, "passed": passed})
        if not passed:
            raise RuntimeError(f"Learnability gate failed: {rows[-1]}")
        del model, optimizer, batch
    ratio = max(row["parameters"] for row in rows) / min(row["parameters"] for row in rows)
    if ratio > 1.05:
        raise ValueError(f"Model parameter budgets differ by more than 5%: {rows}")
    report = {"status": "passed", "arms": rows, "max_parameter_ratio": ratio,
              "gate": "200 updates on eight training terrains; loss down >=25%, RMSE down >=20%, final RMSE <10 dB",
              "full_runs_restart_from_fresh_initialization": True}
    cli.write_json(SUITE / "preflight.json", report)
    return report


def write_checkpoint(path, model, optimizer, scheduler, config, manifest, state):
    cli.save_checkpoint(path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                               "scheduler": scheduler.state_dict(), "config": config, "manifest": manifest,
                               "state": state, "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()})


def train(config, manifest, mirror, pilot_only):
    directory, settings = cli.run_dir(config), config["training"]
    pilot_path = directory / "pilot.json"
    result_path = directory / "training_result.json"
    if pilot_only and pilot_path.exists():
        pilot = json.loads(pilot_path.read_text())
        checkpoint = torch.load(directory / "last.pt", map_location="cpu", weights_only=True)
        if checkpoint["config"] != config or checkpoint["manifest"] != manifest or checkpoint["state"]["updates"] < PILOT_UPDATES:
            raise ValueError("Pilot result has no matching resumable checkpoint")
        return pilot
    if not pilot_only and result_path.exists():
        result = json.loads(result_path.read_text())
        if result["status"] != "converged":
            raise RuntimeError("Previous convergence attempt exhausted the guard")
        return result
    random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    model = CausalBandNet(**config["model"]).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=5,
                         threshold=MIN_DELTA, threshold_mode="abs", min_lr=3e-6)
    state = {"updates": 0, "epoch": 0, "batch_cursor": 0, "best": float("inf"),
             "reference": float("inf"), "stale": 0, "history": []}
    last = directory / "last.pt"
    if last.exists():
        checkpoint = torch.load(last, map_location="cuda", weights_only=True)
        if checkpoint["config"] != config or checkpoint["manifest"] != manifest:
            raise ValueError("Resume identity mismatch")
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        state = checkpoint["state"]
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        torch.cuda.set_rng_state_all([rng.cpu() for rng in checkpoint["cuda_rng"]])
    train_data = source(config, manifest, "train", 128)
    valid_data = source(config, manifest, "validation", 256)
    accumulation = settings["gradient_accumulation"]
    stop = False
    while state["updates"] < MAX_UPDATES:
        model.train()
        loader = cli.make_loader(train_data, config, shuffle=True, seed=settings["seed"] + state["epoch"])
        if len(loader) % accumulation:
            raise ValueError("Training dataset does not form complete accumulation groups")
        iterator = iter(loader)
        for _ in range(state["batch_cursor"]):
            next(iterator)
        optimizer.zero_grad(set_to_none=True)
        for index in range(state["batch_cursor"], len(loader)):
            batch = cli.to_device(next(iterator), "cuda")
            if state["updates"] < 200:
                for group in optimizer.param_groups:
                    group["lr"] = settings["learning_rate"] * (state["updates"] + 1) / 200
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = model(batch["inputs"])
            loss, _ = loss_for(prediction, batch, train_data.geometry, config["loss"])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            (loss / accumulation).backward()
            state["batch_cursor"] = index + 1
            if state["batch_cursor"] % accumulation:
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            state["updates"] += 1
            updates = state["updates"]
            if updates % 100 == 0:
                progress = {"run": config["run_name"], "updates": updates, "epoch": state["epoch"] + 1,
                            "batch_cursor": state["batch_cursor"], "loss": loss.item(), "lr": optimizer.param_groups[0]["lr"]}
                cli.write_json(directory / "progress.json", progress)
                print(json.dumps(progress), flush=True)
            validation_due = updates == PILOT_UPDATES or updates % VALIDATION_INTERVAL == 0
            if validation_due:
                report = evaluate(model, valid_data, config, detailed=True)
                score = report["regions"]["beyond_extent"]["annulus"]["rmse_normalized"]
                if not math.isfinite(score):
                    raise FloatingPointError("Nonfinite validation score")
                scheduler.step(score)
                state["history"].append({"updates": updates, "validation": report, "lr": optimizer.param_groups[0]["lr"]})
                if score < state["best"]:
                    state["best"] = score
                    write_checkpoint(directory / "best.pt", model, optimizer, scheduler, config, manifest, state)
                if score < state["reference"] - MIN_DELTA:
                    state["reference"], state["stale"] = score, 0
                else:
                    state["stale"] += 1
                stop = updates >= MIN_UPDATES and state["stale"] >= PATIENCE
                cli.write_json(directory / "history.json", state["history"])
                print(json.dumps({"event": "validation", "run": config["run_name"], "updates": updates,
                                  "beyond_extent_rmse_db": score * 87, "stale": state["stale"]}), flush=True)
                model.train()
            if updates % 250 == 0 or validation_due:
                write_checkpoint(last, model, optimizer, scheduler, config, manifest, state)
                if updates == PILOT_UPDATES:
                    cli.write_json(pilot_path, {"run": config["run_name"], "updates": updates,
                                               "validation": report, "parameters": sum(p.numel() for p in model.parameters())})
                mirror_directory(directory, mirror)
            if pilot_only and updates == PILOT_UPDATES:
                return json.loads(pilot_path.read_text())
            if stop or updates == MAX_UPDATES:
                break
        if stop or state["updates"] == MAX_UPDATES:
            break
        state["epoch"] += 1
        state["batch_cursor"] = 0
    result = {"status": "converged" if stop else "guard_exhausted", "updates": state["updates"],
              "best_validation_rmse": state["best"], "validations_without_meaningful_improvement": state["stale"]}
    cli.write_json(result_path, result)
    mirror_directory(directory, mirror)
    if not stop:
        raise RuntimeError("Maximum-update guard reached without convergence")
    return result


def evaluate_best(config, manifest, split):
    checkpoint = torch.load(cli.run_dir(config) / "best.pt", map_location="cpu", weights_only=True)
    if checkpoint["config"] != config or checkpoint["manifest"] != manifest:
        raise ValueError("Frozen model identity mismatch")
    model = CausalBandNet(**config["model"]).cuda()
    model.load_state_dict(checkpoint["model"], strict=True)
    report = evaluate(model, source(config, manifest, split, 256), config, detailed=True)
    report.update(run=config["run_name"], split=split, selection="beyond-extent validation",
                  checkpoint_sha256=hashlib.sha256((cli.run_dir(config) / "best.pt").read_bytes()).hexdigest(),
                  test_note="Historical test groups were inspected in earlier studies")
    cli.write_json(cli.run_dir(config) / f"{split}-frozen.json", report)
    return report


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror-root")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    mirror = None
    if args.mirror_root:
        windows = PureWindowsPath(args.mirror_root)
        mirror = Path("/mnt") / windows.drive[0].lower() / Path(*windows.parts[1:]) if os.name != "nt" else Path(args.mirror_root)
        if mirror.name != "polar_completion" or not mirror.is_dir():
            raise ValueError("Mirror must be the existing polar_completion workstream")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA is required")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    verify_baseline()
    base = cli.load_config(cli.DEFAULT_CONFIG)
    manifest = cli.inventory(base)
    configs = [make_config(base, name) for name in ("mamba", "attention")]
    for config in configs:
        snapshot(config, manifest)
    status = {"status": "preflight", "completed": [], "started_at": time.time()}

    def save():
        cli.write_json(SUITE / "status.json", status)
        mirror_directory(SUITE, mirror)

    save()
    try:
        path = SUITE / "preflight.json"
        preflight = json.loads(path.read_text()) if path.exists() else None
        if not preflight or preflight["status"] != "passed":
            preflight = pilot_preflight(configs, manifest)
        save()
        if args.preflight_only:
            return
        pilots = []
        for config in configs:
            status.update(status="pilot_training", active_run=config["run_name"])
            save()
            pilots.append(train(config, manifest, mirror, pilot_only=True))
            status["completed"].append(config["run_name"] + "-pilot")
            save()
        winner = min(range(2), key=lambda i: pilots[i]["validation"]["regions"]["beyond_extent"]["annulus"]["rmse_db"])
        selection = {"selected": configs[winner]["run_name"], "pilot_updates": PILOT_UPDATES,
                     "basis": "Full beyond-training-extent validation, before test evaluation",
                     "scores_db": {r["run"]: r["validation"]["regions"]["beyond_extent"]["annulus"]["rmse_db"] for r in pilots},
                     "paired_terrain_bootstrap": paired_bootstrap(pilots[0]["validation"], pilots[1]["validation"]),
                     "note": "One seed; validation used for selection, not an unbiased transfer estimate"}
        selection_path = SUITE / "selection.json"
        if selection_path.exists() and json.loads(selection_path.read_text()) != selection:
            raise ValueError("Saved pilot selection changed")
        cli.write_json(selection_path, selection)
        status.update(status="training_winner_to_convergence", active_run=configs[winner]["run_name"])
        save()
        result = train(configs[winner], manifest, mirror, pilot_only=False)
        status.update(status="evaluating_frozen_test")
        save()
        test = evaluate_best(configs[winner], manifest, "test")
        cli.write_json(SUITE / "result.json", {"selection": selection, "convergence": result, "winner_test": test,
                                              "note": "Test was previously inspected; no 1024 reference labels or physical calibration"})
        mirror_directory(cli.run_dir(configs[winner]), mirror)
        verify_baseline()
        status.update(status="complete", active_run=None, finished_at=time.time())
        save()
        print(json.dumps({"event": "complete", "selection": selection, "convergence": result}), flush=True)
    except (OSError, RuntimeError, ValueError, AssertionError) as error:
        status.update(status="failed", error=str(error))
        save()
        raise


if __name__ == "__main__":
    main()
