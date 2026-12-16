"""Resume the interrupted axial run and continue full-network training to a plateau.

Each training subprocess writes directly to a file, so a closed terminal cannot break
its stdout pipe. Rerunning this controller resumes any incomplete stage from last.pt.
"""

import argparse
import copy
import fcntl
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import traceback

import run_polar_aspp_ablation as base
import run_polar_bottleneck_ablation as bn


RUNNER = Path(__file__).resolve().with_name("run_polar_axial_finetune.py")
DEFAULT_OUTPUT = "output/polar-axial-finetune-20261130"
INITIAL_STAGE = "p3-full"
STAGE_UPDATES = 10000
LR_FLAGS = {"context": "--lr-context", "decoder_head": "--lr-decoder",
            "encoder": "--lr-encoder"}


def stage_command(output, stage, settings):
    """Recreate the runner command without changing its checkpoint identity."""
    command = [sys.executable, str(RUNNER), "--output", str(output), "--stage", stage,
               "--parent", settings["parent"], "--trainable", settings["trainable"]]
    for group, flag in LR_FLAGS.items():
        if group in settings["lrs"]:
            command.extend([flag, repr(settings["lrs"][group])])
    command.extend(["--steps", str(settings["steps"]), "--interval", str(settings["interval"]),
                    "--schedule", settings["schedule"], "--warmup", str(settings["warmup"]),
                    "--final-scale", repr(settings["final_scale"])])
    if settings["warmup_groups"] is not None:
        command.extend(["--warmup-groups", *settings["warmup_groups"]])
    if settings["schedule"] == "plateau" and settings["early_stop_patience"] is None:
        command.append("--no-early-stop")
    if settings["eval_limit"] is not None:
        command.extend(["--eval-limit", str(settings["eval_limit"])])
    return command


def validate_result_policy(result):
    settings = result["settings"]
    lrs = settings["lrs"]
    if (result["stop_reason"] not in ("budget", "early_stop")
            or settings["trainable"] != "all" or settings["schedule"] != "plateau"
            or settings["early_stop_patience"] is None or settings["eval_limit"] is not None
            or set(lrs) != set(LR_FLAGS)):
        raise ValueError("Expected a completed full-network plateau stage")
    if (not all(math.isfinite(lr) and lr > 0 for lr in lrs.values())
            or not math.isfinite(settings["min_lr"]) or settings["min_lr"] <= 0
            or max(lrs.values()) < settings["min_lr"] * (1 - 1e-9)
            or not 0 < result["schedule"]["scale"] <= 1
            or not math.isfinite(result["tuning"]["rmse_db"])):
        raise ValueError("Invalid LR, schedule scale, or tuning result")


def converged(result):
    """Require a full early-stop patience interval in a stage started at the LR floor."""
    validate_result_policy(result)
    settings = result["settings"]
    return (result["stop_reason"] == "early_stop"
            and max(settings["lrs"].values()) <= settings["min_lr"] * (1 + 1e-9))


def next_settings(result, stage):
    """Restart from the tuning-selected full state at the final effective group LRs."""
    validate_result_policy(result)
    settings = copy.deepcopy(result["settings"])
    scale = max(result["schedule"]["scale"], settings["min_lr"] / max(settings["lrs"].values()))
    settings["lrs"] = {group: lr * scale for group, lr in settings["lrs"].items()}
    settings.update(parent=f"{stage}:best", steps=STAGE_UPDATES, warmup=0, warmup_groups=None)
    return settings


def write_status(output, state, **details):
    base.write_json(output / "continuation-status.json", {
        "state": state, "controller_pid": os.getpid(), "updated_at": time.time(), **details})


def log(output, message):
    with (output / "continuation.log").open("a", encoding="utf-8") as stream:
        stream.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n")


def read_settings(directory):
    return json.loads((directory / "stage.json").read_text())["identity"]["settings"]


def read_result(directory, stage, settings):
    result = bn.read_sealed(directory / "result.json")
    manifest = json.loads((directory / "stage.json").read_text())
    if (result["status"] != "complete" or result["stage"] != stage
            or result["settings"] != settings or result["identity"] != manifest["identity"]):
        raise ValueError(f"Stage result/identity mismatch: {stage}")
    for name, key in (("last.pt", "last_sha256"), ("best.pth", "best_sha256"),
                      ("best_full.pt", "best_full_sha256")):
        if base.file_hash(directory / name) != result[key]:
            raise ValueError(f"Checkpoint hash mismatch: {directory / name}")
    validate_result_policy(result)
    return result


def archive_failure(directory):
    """Preserve a previous interruption before the runner can write a new failure."""
    failure = directory / "failure.json"
    if failure.exists():
        archived = directory / f"failure.previous.{time.time_ns()}.json"
        if archived.exists():
            raise FileExistsError(archived)
        failure.rename(archived)
        return archived.name
    return None


def run_child(output, stage, command, suffix=".log", state="training"):
    log_path = output / f"{stage}{suffix}"
    with log_path.open("a", encoding="utf-8", buffering=1) as stream:
        stream.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] {shlex.join(command)}\n")
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
        write_status(output, state, stage=stage, child_pid=process.pid, log=str(log_path))
        code = process.wait()
    if code:
        raise RuntimeError(f"{stage} exited with status {code}; see {log_path}")


def ensure_stage(output, stage, settings):
    directory = output / stage
    directory.mkdir(exist_ok=True)
    manifest = directory / "stage.json"
    if manifest.exists():
        if read_settings(directory) != settings:
            raise ValueError(f"Existing stage settings differ: {stage}")
    elif (directory / "last.pt").exists():
        raise ValueError(f"Checkpoint without a stage identity: {stage}")
    if (directory / "result.json").exists():
        return read_result(directory, stage, settings)

    # Do not archive another live process's failure or launch a duplicate stage.
    with (directory / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        archived = archive_failure(directory)
        fcntl.flock(lock, fcntl.LOCK_UN)
    if archived:
        log(output, f"{stage}: preserved interruption as {archived}")
    command = stage_command(output, stage, settings)
    log(output, f"{stage}: starting or resuming; output goes directly to {stage}.log")
    run_child(output, stage, command)
    return read_result(directory, stage, settings)


def evaluate_final(output, stage, result):
    path = output / stage / "comparison.json"
    if not path.exists():
        command = [sys.executable, str(RUNNER), "--output", str(output),
                   "--stage", stage, "--evaluate-comparison"]
        run_child(output, stage, command, suffix=".comparison.log", state="evaluating")
    comparison = bn.read_sealed(path)
    if (comparison["stage"] != stage or comparison["best_sha256"] != result["best_sha256"]
            or comparison["best_global_step"] != result["best_global_step"]):
        raise ValueError("Comparison result does not match the tuning-selected checkpoint")
    return comparison


def run_campaign(output):
    stage = INITIAL_STAGE
    settings = read_settings(output / stage)
    number = 0
    while True:
        result = ensure_stage(output, stage, settings)
        log(output, f"{stage}: {result['stop_reason']}; best tuning RMSE "
                    f"{result['tuning']['rmse_db']:.6f} dB at {result['best_global_step']}")
        if converged(result):
            comparison = evaluate_final(output, stage, result)
            summary = {"stage": stage, "reason": "early stop after a stage at the minimum LR",
                       "best_global_step": result["best_global_step"],
                       "best_sha256": result["best_sha256"], "tuning": result["tuning"],
                       "comparison": comparison["comparison"], "completed_at": time.time()}
            path = output / "continuation-result.json"
            if path.exists():
                previous = bn.read_sealed(path)
                if previous["stage"] != stage or previous["best_sha256"] != result["best_sha256"]:
                    raise ValueError("Existing continuation result selects different weights")
            else:
                base.write_json(path, bn.seal(summary))
            write_status(output, "complete", stage=stage, best_sha256=result["best_sha256"],
                         best_global_step=result["best_global_step"],
                         tuning_rmse_db=result["tuning"]["rmse_db"])
            log(output, f"{stage}: converged and comparison evaluated")
            return
        settings = next_settings(result, stage)
        number += 1
        stage = f"p4-cont-{number:04d}"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    if not (output / INITIAL_STAGE / "stage.json").is_file():
        raise FileNotFoundError(f"Missing initial stage: {output / INITIAL_STAGE}")
    with (output / "continuation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run_campaign(output)
        except Exception as error:
            write_status(output, "failed", error_type=type(error).__name__, error=str(error))
            log(output, traceback.format_exc())
            return 1
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
    return 0


if __name__ == "__main__":
    sys.exit(main())
