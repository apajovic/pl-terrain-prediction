"""Run a comparison after an existing Linux training process finishes successfully."""

import argparse
import json
import os
from pathlib import Path
import select
import time

from config import get_config
from run_polar_radiomamba_comparison import (
    config_signature,
    load_result,
    run_comparison,
    run_config,
)
from run_polar_hybrid_experiments import write_json


def dependency_state(config):
    specifications = config.get("comparison.runs")
    if not specifications:
        raise ValueError("Predecessor config has no comparison runs")
    waiting = []
    completed = []
    hashes = set()
    for specification in specifications:
        run_id = specification["id"]
        result = load_result(os.path.join(
            config.get("comparison.output_dir"), run_id, "result.json"
        ))
        if result is None:
            waiting.append(run_id)
            continue
        expected = config_signature(run_config(config, specification))
        if result.get("config_signature") != expected:
            raise ValueError(f"{run_id}: predecessor configuration mismatch")
        status = result.get("status")
        if status == "complete":
            completed.append(run_id)
            hashes.add(result["validation_split_sha256"])
        elif status in ("running", "evaluating"):
            waiting.append(run_id)
        else:
            raise ValueError(f"{run_id}: unexpected predecessor status {status!r}")
    if len(hashes) > 1:
        raise ValueError("Predecessor runs used different validation samples")
    return {
        "completed": completed,
        "waiting": waiting,
        "validation_split_sha256": next(iter(hashes), None),
    }


def run_queue(config, predecessor, predecessor_pid, poll_seconds=300):
    if poll_seconds <= 0:
        raise ValueError("Polling interval must be positive")
    if predecessor_pid <= 0:
        raise ValueError("Predecessor PID must be positive")
    if not hasattr(os, "pidfd_open"):
        raise RuntimeError("Process-safe queueing requires Linux pidfd_open")
    if Path(config.get("comparison.output_dir")).resolve() == Path(
        predecessor.get("comparison.output_dir")
    ).resolve():
        raise ValueError("Queued comparison must have a separate output directory")
    for section in ("data", "training"):
        if config.get(section) != predecessor.get(section):
            raise ValueError(f"Queued and predecessor {section} protocols differ")
    def protocol(value):
        return {
            key: item for key, item in value.get("comparison").items()
            if key not in ("output_dir", "runs")
        }

    if protocol(config) != protocol(predecessor):
        raise ValueError("Queued and predecessor stopping protocols differ")
    state_path = os.path.join(config.get("comparison.output_dir"), "queue.json")
    descriptor = None
    try:
        try:
            descriptor = os.pidfd_open(predecessor_pid)
        except ProcessLookupError:
            pass
        poller = select.poll()
        if descriptor is not None:
            poller.register(descriptor, select.POLLIN)
        while True:
            state = dependency_state(predecessor)
            alive = descriptor is not None and not poller.poll(0)
            if not alive:
                if state["waiting"]:
                    raise RuntimeError(
                        "Predecessor exited before completing: "
                        + ", ".join(state["waiting"])
                        + ". Resume it and restart this queue with its new PID."
                    )
                break
            state.update({
                "status": "waiting",
                "predecessor_pid": predecessor_pid,
                "updated_at": time.time(),
            })
            write_json(state_path, state)
            print(f"[queue] {json.dumps(state)}", flush=True)
            time.sleep(poll_seconds)
        write_json(state_path, {"status": "running", "updated_at": time.time()})
        print("[queue] Predecessor complete and exited; starting queued models", flush=True)
        results = run_comparison(
            config, expected_validation_hash=state["validation_split_sha256"]
        )
        write_json(state_path, {"status": "complete", "updated_at": time.time()})
        return results
    except Exception as error:
        write_json(state_path, {
            "status": "failed", "error": str(error), "updated_at": time.time()
        })
        print(f"[queue] FAILED: {error}", flush=True)
        raise
    finally:
        if descriptor is not None:
            os.close(descriptor)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--after-config", required=True)
    parser.add_argument("--after-pid", type=int, required=True)
    parser.add_argument("--poll-seconds", type=float, default=300)
    args = parser.parse_args()
    run_queue(
        get_config(args.config), get_config(args.after_config),
        args.after_pid, args.poll_seconds,
    )
