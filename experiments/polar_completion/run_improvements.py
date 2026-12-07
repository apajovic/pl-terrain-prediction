"""Run five cumulative, convergence-based ablations without altering the baseline."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import subprocess
import sys
import time

import torch

from src.python.metrics import rmse_to_dB

from . import cli
from .model import PolarCompletionNet, distance_anchor_baseline


SUITE = cli.EXPERIMENT / "artifacts" / "improvement-suite"
BASELINE = "oracle-radial-gru-seed42"
BASELINE_SHA256 = "dcab7ca74c5ac87f6427abf81ded5d16ea5a9eee6cc5ac8a095755092b7d751c"


def configurations(base):
    changes = (
        ("residual", {"residual_prediction": True, "db_scale": rmse_to_dB(1)}),
        ("channel-norm", {"normalization": "channel"}),
        ("relative-coordinates", {"relative_coordinates": True}),
        ("angular-convgru", {"angular_recurrence": True}),
        ("mse-primary", {}),
    )
    current = copy.deepcopy(base)
    current["data"]["db_scale"] = rmse_to_dB(1)
    result = []
    for index, (name, model_changes) in enumerate(changes, 1):
        current["model"].update(model_changes)
        if index == 5:
            current["loss"].update(polar_weight=0.1, cartesian_weight=1.0, gradient_weight=0.01)
        current["run_name"] = f"oracle-v2-{index:02d}-{name}-seed42"
        result.append(copy.deepcopy(current))
    return result


def verify_baseline():
    path = cli.EXPERIMENT / "artifacts" / BASELINE / "best.pt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != BASELINE_SHA256:
        raise ValueError("The original checkpoint does not match the recorded frozen baseline")


def mirror_directory(directory, mirror_root):
    if mirror_root is None:
        return
    destination = mirror_root / "artifacts" / directory.relative_to(cli.EXPERIMENT / "artifacts")
    hashes = {}
    for source in sorted(directory.rglob("*")):
        if not source.is_file() or source.suffix == ".tmp" or source.name == "mirror_manifest.json":
            continue
        relative = source.relative_to(directory)
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        contents = source.read_bytes()
        signature = hashlib.sha256(contents).hexdigest()
        if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != signature:
            temporary = target.with_suffix(target.suffix + ".tmp")
            temporary.write_bytes(contents)
            temporary.replace(target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != signature:
            raise OSError(f"Mirrored artifact hash mismatch: {target}")
        hashes[str(relative)] = signature
    cli.write_json(destination / "mirror_manifest.json", hashes)


def preflight(configs):
    config = configs[0]
    manifest = cli.inventory(config)
    original = torch.load(cli.EXPERIMENT / "artifacts" / BASELINE / "best.pt",
                          map_location="cpu", weights_only=True)
    if original["manifest"] != manifest:
        raise ValueError("Ablation splits differ from the original terrain-group partition")
    legacy = PolarCompletionNet(**original["config"]["model"])
    legacy.load_state_dict(original["model"], strict=True)
    del legacy, original
    rows = []
    device = torch.device("cuda")
    for config in configs:
        torch.manual_seed(config["training"]["seed"])
        model = PolarCompletionNet(**config["model"]).to(device)
        for transfer in (False, True):
            source = cli.dataset(config, manifest, "train", transfer)
            batch = cli.to_device(next(iter(torch.utils.data.DataLoader(source, batch_size=2))), device)
            model.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                prediction = model(batch["inputs"])
            loss, _ = cli.completion_loss(prediction.float(), batch, source.geometry, config["loss"])
            loss.backward()
            if not torch.isfinite(loss) or not all(
                p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
            ):
                raise FloatingPointError(f"Invalid CUDA forward/backward: {config['run_name']}")
        rows.append({"run": config["run_name"], "parameters": sum(p.numel() for p in model.parameters())})
        del model
    checked = {}
    for split in ("train", "validation"):
        source = cli.dataset(configs[0], manifest, split)
        count = 0
        with torch.inference_mode():
            for batch in cli.make_loader(source, configs[0]):
                distance_anchor_baseline(batch["inputs"].to(device))
                count += len(batch["name"])
        checked[split] = count
        print(json.dumps({"event": "anchors_verified", "split": split, "samples": count}), flush=True)
    result = {"status": "passed", "optimizer_updates": 0, "models": rows,
              "anchor_coverage": checked, "baseline_sha256": BASELINE_SHA256}
    cli.write_json(SUITE / "preflight.json", result)
    return result


def comparison(configs):
    rows = []
    for name in (BASELINE, *(config["run_name"] for config in configs)):
        directory = cli.EXPERIMENT / "artifacts" / name
        report = directory / "experiment_result.json"
        if not report.exists():
            continue
        result = json.loads(report.read_text(encoding="utf-8"))
        row = {"run": name, "training": result["training"]}
        for stage in ("in-scale", "transfer"):
            metrics = result[stage]["metrics"]["network"]
            row[stage] = {region: {**values, "rmse_db": rmse_to_dB(values["rmse_normalized"])
                                   if values["rmse_normalized"] is not None else None}
                          for region, values in metrics.items()}
        rows.append(row)
    cli.write_json(SUITE / "comparison.json", {
        "protocol": "Cumulative ablations; train and select on 64-to-128; frozen 128-to-256 evaluation",
        "test_set_note": "Existing test examples were previously inspected; not a new untouched holdout",
        "runs": rows,
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror-root", help="Optional Windows experiment directory for verified artifact copies")
    args = parser.parse_args(argv)
    mirror_root = None
    if args.mirror_root:
        windows = PureWindowsPath(args.mirror_root)
        mirror_root = (Path("/mnt") / windows.drive[0].lower() / Path(*windows.parts[1:])
                       if os.name != "nt" and windows.drive else Path(args.mirror_root))
        if mirror_root.name != cli.EXPERIMENT.name or not mirror_root.is_dir():
            raise ValueError("Mirror root must be the existing polar_completion experiment directory")
    if not torch.cuda.is_available():
        raise RuntimeError("The ablation suite requires the existing CUDA environment")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    verify_baseline()
    paths = []
    raw_configs = configurations(json.loads(cli.DEFAULT_CONFIG.read_text(encoding="utf-8")))
    for index, config in enumerate(raw_configs, 1):
        path = SUITE / "configs" / f"{index:02d}.json"
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != config:
            raise ValueError(f"Refusing to overwrite an existing ablation configuration: {path}")
        cli.write_json(path, config)
        paths.append(path)
    configs = [cli.load_config(path) for path in paths]
    status = {"status": "preflight", "runs": [config["run_name"] for config in configs],
              "completed": [], "started_at": time.time()}

    def save_status():
        cli.write_json(SUITE / "status.json", status)
        mirror_directory(SUITE, mirror_root)

    save_status()
    try:
        preflight(configs)
        save_status()
        for path, config in zip(paths, configs):
            name, directory = config["run_name"], cli.run_dir(config)
            directory.mkdir(parents=True, exist_ok=True)
            status.update(status="training", active_run=name)
            save_status()
            print(json.dumps({"event": "starting_ablation", "run": name}), flush=True)
            command = [sys.executable, "-u", "-m", "experiments.polar_completion.run_experiment", "--config", str(path)]
            with (directory / "training.log").open("a", encoding="utf-8", buffering=1) as log:
                with subprocess.Popen(command, cwd=cli.ROOT, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
                    for line in process.stdout:
                        log.write(line)
                        print(line, end="", flush=True)
                        if '"validation_annulus_rmse"' in line:
                            mirror_directory(directory, mirror_root)
                    code = process.wait()
                if code:
                    raise subprocess.CalledProcessError(code, command)
            verify_baseline()
            mirror_directory(directory, mirror_root)
            status["completed"].append(name)
            comparison(configs)
            save_status()
        status.update(status="complete", active_run=None, finished_at=time.time())
        save_status()
        print(json.dumps({"event": "suite_complete", "comparison": str(SUITE / "comparison.json")}), flush=True)
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
        status.update(status="failed", error=str(error))
        save_status()
        raise


if __name__ == "__main__":
    main()
