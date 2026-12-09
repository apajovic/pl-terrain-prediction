"""Corrected strict pair, validation-selected full extent, and safe center conditioning."""

import argparse
import copy
import hashlib
import io
import json
import os
from pathlib import Path, PureWindowsPath
import platform
import shutil
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .. import cli
from ..pathloss_rollout.data import RolloutDataset
from ..pathloss_rollout.model import PolarBandNet
from ..pathloss_rollout.runner import paired_bootstrap
from ..run_improvements import mirror_directory, verify_baseline
from .data import LocalDataset, verify_prediction_provenance
from .engine import dataset, frozen_report, loss_for, train, training_prediction
from .model import LocalBandNet


CODE = Path(__file__).resolve().parent
SUITE = cli.EXPERIMENT / "artifacts" / "pathloss-rollout-v2-suite"
CACHE = cli.EXPERIMENT / "artifacts" / "pathloss-rollout-v2-centers"


def smoke(base, manifest, mirror):
    """Exercise checkpoint/resume and evaluation before expensive real runs."""
    from unittest.mock import patch
    from . import engine

    small = {"splits": {"train": manifest["splits"]["train"][:16],
                        "validation": manifest["splits"]["validation"][:8], "test": []},
             "pair_sha256": manifest["pair_sha256"], "smoke_subset_only": True}
    rows = []
    for conditioned in (False, True):
        config = make_config(base, f"smoke-{time.time_ns()}", True, conditioned,
                             "oracle" if conditioned else "terrain_only")
        config["model"]["width"] = 8
        config["training"].update(batch_size=2, gradient_accumulation=1, warmup_epochs=1,
                                  minimum_epochs=2, epochs=3, early_stopping_patience=1,
                                  early_stopping_min_delta=100.0, num_workers=0)
        snapshot(config, small)
        calls = 0
        native = engine.evaluate

        def interrupt(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("expected_smoke_interruption")
            return native(*args, **kwargs)

        try:
            with patch.object(engine, "evaluate", interrupt):
                train(config, small, mirror)
        except RuntimeError as error:
            if str(error) != "expected_smoke_interruption":
                raise
        else:
            raise AssertionError("Resume smoke did not reach its intended interruption")
        result = train(config, small, mirror)
        report = frozen_report(config, small, "validation", 256)
        if result["epochs"] != 2 or report["samples"] != 8:
            raise AssertionError("Resume/evaluation smoke produced incorrect counts")
        rows.append({"run": config["run_name"], "conditioned": conditioned,
                     "resume": "passed", "frozen_evaluation": "passed", "result": result})
    cli.write_json(SUITE / "smoke.json", {"status": "passed", "models": rows})
    mirror_directory(SUITE, mirror)
    print(json.dumps({"event": "smoke_passed", "models": rows}), flush=True)


def snapshot(config, manifest):
    directory = cli.run_dir(config)
    paths = [*CODE.glob("*.py"), *(CODE.parent / "pathloss_rollout").glob("*.py"),
             *cli.EXPERIMENT.glob("*.py"), cli.DEFAULT_CONFIG,
             cli.ROOT / "src" / "python" / "models" / "polar_transunet.py"]
    signatures = {str(path.relative_to(cli.ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    manifest_path = directory / "source_manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != signatures:
            raise ValueError(f"Source changed for existing run: {directory}")
        if json.loads((directory / "training_config.json").read_text()) != config:
            raise ValueError("Existing run configuration changed")
        if json.loads((directory / "split.json").read_text()) != manifest:
            raise ValueError("Existing run split changed")
        return
    for path in paths:
        target = directory / "source" / path.relative_to(cli.ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    cli.write_json(manifest_path, signatures)
    cli.write_json(directory / "training_config.json", config)
    cli.write_json(directory / "split.json", manifest)


def make_config(base, name, feedback, full=False, conditioning="terrain_only"):
    config = copy.deepcopy(base)
    conditioned = conditioning != "terrain_only"
    config.update(run_name=f"pathloss-rollout-v2-{name}-seed42",
                  model={"use_feedback": feedback, "width": 64, "core": 8,
                         "context_halo": 12, "conditioned": conditioned})
    config["data"].update(conditioning=conditioning, db_scale=87.0)
    config["training"].update(batch_size=8, gradient_accumulation=2, precision="amp_bf16")
    config["protocol"] = {
        "training_outer_side": 256 if full else 128,
        "training_stop_radii": [80, 96, 112, 128] if full else [64],
        "selection_region": "beyond_extent" if full else "in_extent",
        "selection_annulus": [64, 128] if full else [32, 64],
        "known_side": 128 if conditioned else 0,
        "target": "unchanged PNG/255", "teacher_forcing": False,
        "historical_holdout_previously_inspected": True,
        "effective_batch_size": 16,
    }
    if conditioning == "predictions":
        config["protocol"].update(prediction_dir=str(CACHE),
                                 upstream_training_centers="in_sample_not_out_of_fold",
                                 upstream_validation_test_centers="held_out_terrain_groups")
    return config


def preflight(configs, manifest):
    names, seen = [], set()
    for name in manifest["splits"]["train"]:
        group = name.split("_", 1)[0]
        if group not in seen:
            names.append(name)
            seen.add(group)
        if len(names) == 8:
            break
    rows = []
    for config in configs:
        torch.manual_seed(42)
        model = LocalBandNet(**config["model"]).cuda()
        memory = {}
        for side in (128, 256):
            source = dataset(config, manifest, "train", side)
            batch = cli.to_device(next(iter(DataLoader(Subset(source, range(8)), batch_size=8))), "cuda")
            torch.cuda.reset_peak_memory_stats()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = training_prediction(model, batch, source.geometry, side // 2)
            loss, _ = loss_for(prediction, batch, source.geometry, config["loss"])
            loss.backward()
            if not torch.isfinite(loss) or not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError("Full physical-batch CUDA backward failed")
            memory[str(side)] = torch.cuda.max_memory_allocated()
            model.zero_grad(set_to_none=True)
            del batch, prediction, loss
        source = LocalDataset(names, config["data"], 128)
        batch = cli.to_device(next(iter(DataLoader(source, batch_size=8))), "cuda")
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

        def score():
            with torch.no_grad():
                loss, cart = loss_for(model(batch["inputs"]), batch, source.geometry, config["loss"])
                rmse = (((cart - batch["cart_target"]).square() * batch["cart_mask"]).sum() / batch["cart_mask"].sum()).sqrt().item() * 87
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
        rows.append({"run": config["run_name"], "parameters": sum(p.numel() for p in model.parameters()),
                     "train_subset": names, "initial_loss": initial_loss, "final_loss": final_loss,
                     "initial_rmse_db": initial_db, "final_rmse_db": final_db, "passed": passed,
                     "physical_batch": 8, "effective_batch": 16, "peak_allocated_bytes": memory})
        cli.write_json(SUITE / "preflight.json", {"status": "running", "models": rows})
        if not passed:
            raise RuntimeError(f"Training-only learning gate failed: {rows[-1]}")
        del model, optimizer, batch
    # The optional seven-channel center input also has to fit a full-length backward.
    conditioned = make_config(configs[0], "shape-preflight", True, True, "oracle")
    model = LocalBandNet(**conditioned["model"]).cuda()
    source = dataset(conditioned, manifest, "train")
    batch = cli.to_device(next(iter(DataLoader(Subset(source, range(8)), batch_size=8))), "cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        prediction = model(batch["inputs"])
    loss, _ = loss_for(prediction, batch, source.geometry, conditioned["loss"])
    loss.backward()
    if not torch.isfinite(loss) or not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
        raise FloatingPointError("Conditioned full-length CUDA backward failed")
    if rows[0]["parameters"] != rows[1]["parameters"]:
        raise ValueError("Strict comparison parameter counts differ")
    report = {"status": "passed", "models": rows, "conditioned_full_length_backward": "passed",
              "precision": "amp_bf16", "precision_reason": "FP16 overflows even at loss scale 1 in the width-64 model; BF16 and FP32 gradients are finite",
              "gate": "Both: loss decreases >=25%, RMSE decreases >=20%, final eight-training-terrain RMSE <10 dB",
              "fresh_initialization_for_training": True}
    cli.write_json(SUITE / "preflight.json", report)
    return report


@torch.inference_mode()
def cache_centers(manifest, base, mirror):
    directory = cli.EXPERIMENT / "artifacts" / "pathloss-rollout-v1-oneshot-seed42"
    path = directory / "best.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["manifest"] != manifest or checkpoint["config"]["model"]["multi_shot"]:
        raise ValueError("Upstream model does not have the required independent-terrain training split")
    if checkpoint["config"]["protocol"]["training_outer_side"] != 128:
        raise ValueError("Upstream predictor context must be its native 128-side extent")
    signature = hashlib.sha256(path.read_bytes()).hexdigest()
    provenance_path = CACHE / "provenance.json"
    if provenance_path.exists():
        report = verify_prediction_provenance(provenance_path, manifest, 128, 256)
        if report["upstream_checkpoint_sha256"] != signature:
            raise ValueError("Upstream checkpoint changed")
        for name, digest in report["prediction_sha256"].items():
            if hashlib.sha256((CACHE / Path(name).with_suffix(".npy")).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Cache hash changed: {name}")
        return report
    model = PolarBandNet(**checkpoint["config"]["model"]).cuda().eval().requires_grad_(False)
    model.load_state_dict(checkpoint["model"], strict=True)
    names = [name for split in manifest["splits"].values() for name in split]
    source = RolloutDataset(names, base["data"], 128)
    hashes = {}
    CACHE.mkdir(parents=True, exist_ok=True)
    for batch in cli.make_loader(source, base):
        batch = cli.to_device(batch, "cuda")
        predictions = source.geometry.to_cartesian(model(batch["inputs"]).float())[:, 0].cpu().numpy()
        for name, values in zip(batch["name"], predictions):
            contents = io.BytesIO()
            np.save(contents, values.astype(np.float32), allow_pickle=False)
            contents = contents.getvalue()
            target = CACHE / Path(name).with_suffix(".npy")
            temporary = target.with_suffix(".tmp")
            temporary.write_bytes(contents)
            temporary.replace(target)
            hashes[name] = hashlib.sha256(contents).hexdigest()
        if len(hashes) % 2048 == 0:
            print(json.dumps({"event": "upstream_cache", "complete": len(hashes), "total": len(names)}), flush=True)
    report = {"status": "complete", "pair_sha256": manifest["pair_sha256"], "known_side": 128,
              "source_context_side": 128, "canonical_side": 256, "target_encoding": "PNG/255",
              "trained_terrain_groups": sorted({name.split("_", 1)[0] for name in manifest["splits"]["train"]}),
              "upstream_checkpoint_sha256": signature, "prediction_sha256": hashes,
              "training_centers": "in_sample_not_out_of_fold", "validation_test_centers": "held_out_terrain_groups",
              "units": "canonical pixels; physical spacing unverified"}
    cli.write_json(provenance_path, report)
    verify_prediction_provenance(provenance_path, manifest, 128, 256)
    mirror_directory(CACHE, mirror)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror-root")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args(argv)
    mirror = None
    if args.mirror_root:
        windows = PureWindowsPath(args.mirror_root)
        mirror = Path("/mnt") / windows.drive[0].lower() / Path(*windows.parts[1:]) if os.name != "nt" else Path(args.mirror_root)
        if mirror.name != "polar_completion" or not mirror.is_dir():
            raise ValueError("Mirror must be the existing polar_completion workstream")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 support is required for the numerically verified v2 protocol")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    verify_baseline()
    base = cli.load_config(cli.DEFAULT_CONFIG)
    manifest = cli.inventory(base)
    if args.smoke_only:
        smoke(base, manifest, mirror)
        return
    configs = [make_config(base, "strict-state", False), make_config(base, "strict-feedback", True)]
    for config in configs:
        snapshot(config, manifest)
    cli.write_json(SUITE / "runtime.json", {"python": platform.python_version(), "torch": str(torch.__version__),
                                          "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name()})
    status = {"status": "preflight", "completed": [], "started_at": time.time()}

    def save():
        cli.write_json(SUITE / "status.json", status)
        mirror_directory(SUITE, mirror)

    def run(config):
        snapshot(config, manifest)
        status.update(status="training", active_run=config["run_name"])
        save()
        train(config, manifest, mirror)
        status["completed"].append(config["run_name"])
        save()

    save()
    try:
        path = SUITE / "preflight.json"
        report = json.loads(path.read_text()) if path.exists() else None
        if not report or report["status"] != "passed":
            report = preflight(configs, manifest)
        print(json.dumps({"event": "preflight_passed", "models": report["models"]}), flush=True)
        save()
        if args.preflight_only:
            return
        for config in configs:
            run(config)
        # Freeze the architecture using VALIDATION ONLY, before any v2 test evaluation.
        validation = [frozen_report(config, manifest, "validation") for config in configs]
        winner = min(range(2), key=lambda i: validation[i]["regions"]["beyond_extent"]["annulus"]["rmse_db"])
        selection = {"selected": configs[winner]["run_name"], "use_feedback": configs[winner]["model"]["use_feedback"],
                     "basis": "Beyond-training-extent validation RMSE; not test-based architecture selection",
                     "strict_checkpoint_selection": "In-extent validation annulus 32..64 only",
                     "validation_rmse_db": {r["run"]: r["regions"]["beyond_extent"]["annulus"]["rmse_db"] for r in validation}}
        cli.write_json(SUITE / "architecture_selection.json", selection)
        full = make_config(base, "full", selection["use_feedback"], True)
        run(full)
        status.update(status="generating_upstream_cache", active_run=None)
        save()
        cache_centers(manifest, base, mirror)
        oracle = make_config(base, "full-oracle", selection["use_feedback"], True, "oracle")
        predicted = make_config(base, "full-predictions", selection["use_feedback"], True, "predictions")
        conditioned_validation = []
        for config in (oracle, predicted):
            run(config)
            conditioned_validation.append(frozen_report(config, manifest, "validation", conditioning="predictions", prediction_dir=str(CACHE)))
        raw_validation = frozen_report(full, manifest, "validation")
        pipeline_validation = [raw_validation, *conditioned_validation]
        pipeline = min(pipeline_validation, key=lambda report: report["regions"]["beyond_extent"]["annulus"]["rmse_db"])
        cli.write_json(SUITE / "pipeline_selection.json", {
            "selected": pipeline["run"], "selection_split": "validation", "selection_region": [64, 128],
            "conditioning_at_inference": pipeline["conditioning"],
            "validation_rmse_db": {r["run"]: r["regions"]["beyond_extent"]["annulus"]["rmse_db"] for r in pipeline_validation}})
        status.update(status="evaluating_frozen_test", active_run=None)
        save()
        strict_test = [{"in_extent": frozen_report(config, manifest, "test", 128),
                        "beyond_extent": frozen_report(config, manifest, "test")} for config in configs]
        full_test = frozen_report(full, manifest, "test")
        conditioned_test = [{"run": config["run_name"],
                             "oracle_center": frozen_report(config, manifest, "test", conditioning="oracle"),
                             "predicted_center": frozen_report(config, manifest, "test", conditioning="predictions", prediction_dir=str(CACHE))}
                            for config in (oracle, predicted)]
        reference_dir = cli.EXPERIMENT / "artifacts" / "pathloss-rollout-v1-oneshot-seed42"
        reference = json.loads((reference_dir / "evaluation.json").read_text())
        if reference["checkpoint_sha256"] != hashlib.sha256((reference_dir / "best.pt").read_bytes()).hexdigest():
            raise ValueError("Frozen v1 reference checkpoint changed")
        comparison = {"strict": strict_test, "strict_feedback_minus_state": paired_bootstrap(strict_test[0]["beyond_extent"], strict_test[1]["beyond_extent"]),
                      "full_extent": full_test, "conditioned": conditioned_test,
                      "frozen_v1_oneshot_reference": reference,
                      "full_minus_v1_oneshot": paired_bootstrap(reference["transfer"], full_test),
                      "selected_architecture": selection, "selected_pipeline": pipeline["run"],
                      "full_extent_note": "Same-extent held-out-terrain generalization, NOT distance extrapolation",
                      "conditioning_note": "Upstream training centers are in-sample, validation/test centers are held-out by terrain; not OOF",
                      "1024_note": "No 1024 labels or verified physical spacing: no demonstrated 1024 accuracy"}
        cli.write_json(SUITE / "comparison.json", comparison)
        for config in (*configs, full, oracle, predicted):
            mirror_directory(cli.run_dir(config), mirror)
        verify_baseline()
        status.update(status="complete", active_run=None, finished_at=time.time())
        save()
        print(json.dumps({"event": "suite_complete", "selected_pipeline": pipeline["run"]}), flush=True)
    except (OSError, RuntimeError, ValueError, AssertionError) as error:
        status.update(status="failed", error=str(error))
        save()
        raise


if __name__ == "__main__":
    main()
