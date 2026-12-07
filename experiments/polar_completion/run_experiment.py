"""Run authorized convergence training followed by frozen held-out evaluations."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil

import torch

from . import cli


def source_snapshot(directory, config_path=cli.DEFAULT_CONFIG):
    files = [
        *cli.EXPERIMENT.glob("*.py"), cli.DEFAULT_CONFIG,
        cli.EXPERIMENT / "requirements.txt", Path(config_path),
        cli.ROOT / "src" / "python" / "models" / "polar_transunet.py",
    ]
    signatures = {
        str(path.relative_to(cli.ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files
    }
    destination = directory / "source_manifest.json"
    if destination.exists():
        previous = json.loads(destination.read_text(encoding="utf-8"))
        if previous != signatures:
            raise ValueError("Training source differs from the saved source snapshot")
        return signatures
    for path in files:
        target = directory / "source" / path.relative_to(cli.ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    cli.write_json(destination, signatures)
    return signatures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=cli.DEFAULT_CONFIG)
    args = parser.parse_args(argv)
    config = cli.load_config(args.config)
    if config["training"]["device"] != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("The authorized run requires the verified CUDA environment")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    directory = cli.run_dir(config)
    directory.mkdir(parents=True, exist_ok=True)
    source_snapshot(directory, args.config.resolve())
    runtime = {
        "python": platform.python_version(), "pytorch": str(torch.__version__),
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0), "torch_cpu_threads": torch.get_num_threads(),
        "allow_tf32": True, "cudnn_benchmark": True,
    }
    runtime_path = directory / "runtime.json"
    if not runtime_path.exists():
        cli.write_json(runtime_path, runtime)
    print(json.dumps({"event": "runtime_verified", **runtime}), flush=True)
    cli.prepare(config)
    result_path = directory / "training_result.json"
    training = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else None
    if training is None or training["status"] != "converged":
        training = cli.train(config, resume=(directory / "last.pt").exists())
    if training["status"] != "converged":
        raise RuntimeError("Epoch guard reached without convergence; do not treat this as a completed run")
    results = {"training": training}
    for stage in ("in-scale", "transfer"):
        path = directory / f"test-{stage}.json"
        results[stage] = (
            json.loads(path.read_text(encoding="utf-8")) if path.exists()
            else cli.evaluate(config, stage)
        )
    cli.write_json(directory / "experiment_result.json", results)
    print(json.dumps({
        "event": "experiment_complete", "training": training,
        "in_scale_metrics": results["in-scale"]["metrics"],
        "transfer_metrics": results["transfer"]["metrics"],
    }, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
