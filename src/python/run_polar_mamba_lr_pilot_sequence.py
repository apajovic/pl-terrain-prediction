"""Screen RadioMamba learning rates, then train it and apply the finalist gate."""

import argparse
import copy
import math
import os
import time

from config import get_config
from run_polar_radiomamba_comparison import (
    config_signature,
    load_result,
    run_comparison,
    run_config,
)
from run_polar_hybrid_experiments import write_json


PILOT_LRS = (0.0004, 0.0006, 0.0008, 0.0012, 0.0016, 0.0024)
PILOT_STEPS = 200
PILOT_TOLERANCE = 0.10


def _specification(config, run_id):
    matches = [
        item for item in config.get("comparison.runs")
        if item.get("id") == run_id
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {run_id!r} run specification")
    return matches[0]


def _read_completed(config, run_id, validation_hash):
    path = os.path.join(config.get("comparison.output_dir"), run_id, "result.json")
    result = load_result(path)
    if result is None or result.get("status") != "complete":
        raise ValueError(f"{run_id}: expected a completed result")
    expected = config_signature(run_config(config, _specification(config, run_id)))
    if result.get("config_signature") != expected:
        raise ValueError(f"{run_id}: configuration signature mismatch")
    if (
        validation_hash is not None
        and result.get("validation_split_sha256") != validation_hash
    ):
        raise ValueError(f"{run_id}: validation split mismatch")
    metrics = result.get("best_checkpoint_metrics")
    if not metrics or not math.isfinite(float(metrics["masked_cartesian_mse"])):
        raise ValueError(f"{run_id}: valid final masked Cartesian MSE is missing")
    return result


def _validate_protocols(medium_config, transformer_config, radio_config):
    for section in ("data",):
        expected = medium_config.get(section)
        if transformer_config.get(section) != expected or radio_config.get(section) != expected:
            raise ValueError(f"Comparison {section} configurations differ")
    baseline_training = copy.deepcopy(medium_config.get("training"))
    transformer_training = copy.deepcopy(transformer_config.get("training"))
    radio_training = copy.deepcopy(radio_config.get("training"))
    baseline_training.pop("lr", None)
    transformer_training.pop("lr", None)
    radio_training.pop("lr", None)
    if baseline_training != transformer_training or baseline_training != radio_training:
        raise ValueError("Comparison training settings differ beyond the allowed LR override")
    for key, value in medium_config.get("comparison").items():
        if key in ("output_dir", "runs"):
            continue
        if transformer_config.get(f"comparison.{key}") != value:
            raise ValueError(f"Transformer comparison protocol differs at {key}")
        if radio_config.get(f"comparison.{key}") != value:
            raise ValueError(f"RadioMamba comparison protocol differs at {key}")


def _make_pilot_config(base, learning_rate, output_dir):
    config = copy.deepcopy(base)
    config.set("training.lr", float(learning_rate))
    config.set("comparison.output_dir", output_dir)
    config.set("comparison.max_optimizer_steps", PILOT_STEPS)
    config.set("comparison.validation_interval_steps", PILOT_STEPS)
    config.set("comparison.early_stopping_patience", 2)
    return config


def _run_lr_pilot(radio_config, validation_hash, sequence_path):
    base_output = radio_config.get("comparison.output_dir")
    pilot_root = os.path.join(
        os.path.dirname(base_output), "polar-mamba-lr-pilot"
    )
    results = []
    for learning_rate in PILOT_LRS:
        lr_name = f"lr_{learning_rate:.4g}".replace(".", "p")
        config = _make_pilot_config(
            radio_config, learning_rate, os.path.join(pilot_root, lr_name)
        )
        specification = _specification(config, "radiomamba")
        run_comparison(
            config,
            only=["radiomamba"],
            expected_validation_hash=validation_hash,
        )
        result = _read_completed(config, "radiomamba", validation_hash)
        results.append({
            "learning_rate": learning_rate,
            "masked_cartesian_mse": float(
                result["best_checkpoint_metrics"]["masked_cartesian_mse"]
            ),
            "train_loss": float(result["history"][-1]["train_loss"]),
            "parameters": result["parameters"],
            "optimizer_steps": result["completed_optimizer_steps"],
            "config_signature": result["config_signature"],
            "result_path": os.path.join(
                config.get("comparison.output_dir"),
                specification["id"],
                "result.json",
            ),
        })
        write_json(sequence_path, {
            "status": "running_lr_pilot",
            "completed_pilot_rates": results,
            "validation_split_sha256": validation_hash,
            "updated_at": time.time(),
        })
    baseline = next(item for item in results if item["learning_rate"] == PILOT_LRS[0])
    if not math.isfinite(baseline["train_loss"]):
        raise ValueError("Baseline LR pilot produced nonfinite training loss")
    acceptable = [
        item for item in results
        if math.isfinite(item["train_loss"])
        and item["train_loss"] <= baseline["train_loss"] * 1.25
        and item["masked_cartesian_mse"]
        <= baseline["masked_cartesian_mse"] * (1.0 + PILOT_TOLERANCE)
    ]
    if not acceptable:
        raise ValueError("No LR pilot candidate passed the stability screen")
    selected = max(acceptable, key=lambda item: item["learning_rate"])
    selection = {
        "pilot_steps": PILOT_STEPS,
        "baseline_lr": PILOT_LRS[0],
        "validation_tolerance": PILOT_TOLERANCE,
        "selection_rule": (
            "Choose the highest LR with finite loss, train loss within 25% "
            "of baseline, and final masked Cartesian MSE within 10% of baseline."
        ),
        "selected_lr": selected["learning_rate"],
        "candidates": results,
        "updated_at": time.time(),
    }
    write_json(os.path.join(pilot_root, "lr-selection.json"), selection)
    return selection


def _archive_incompatible_zero_step_result(radio_config):
    specification = _specification(radio_config, "radiomamba")
    run = run_config(radio_config, specification)
    output = os.path.dirname(run.get("training.checkpoint_path"))
    result_path = os.path.join(output, "result.json")
    existing = load_result(result_path)
    if existing is None:
        return
    signature = config_signature(run)
    if existing.get("config_signature") == signature:
        return
    checkpoint = run.get("training.checkpoint_path")
    if (
        existing.get("status") != "running"
        or int(existing.get("completed_optimizer_steps", -1)) != 0
        or os.path.exists(checkpoint)
    ):
        raise ValueError(
            "Refusing to replace RadioMamba result with progress or a checkpoint"
        )
    archive_path = os.path.join(output, "result.before_lr_pilot.json")
    if os.path.exists(archive_path):
        raise FileExistsError(f"Refusing to overwrite {archive_path}")
    os.replace(result_path, archive_path)
    config_path = os.path.join(output, "config.json")
    config_archive = os.path.join(output, "config.before_lr_pilot.json")
    if os.path.exists(config_path):
        if os.path.exists(config_archive):
            raise FileExistsError(f"Refusing to overwrite {config_archive}")
        os.replace(config_path, config_archive)


def run_sequence(medium_config, transformer_config, radio_config):
    _validate_protocols(medium_config, transformer_config, radio_config)
    transformer_output = transformer_config.get("comparison.output_dir")
    sequence_path = os.path.join(transformer_output, "sequence.json")
    if os.path.exists(os.path.join(transformer_output, "queue.json")):
        write_json(os.path.join(transformer_output, "queue.json"), {
            "status": "superseded",
            "reason": "Replaced by matched -> RadioMamba LR pilot -> RadioMamba",
            "updated_at": time.time(),
        })

    medium = _read_completed(
        medium_config, "medium_transformer", None
    )
    validation_hash = medium["validation_split_sha256"]
    medium_mse = float(medium["best_checkpoint_metrics"]["masked_cartesian_mse"])

    matched_spec = _specification(transformer_config, "matched_transformer")
    matched_path = os.path.join(
        transformer_output, "matched_transformer", "result.json"
    )
    matched = load_result(matched_path)
    if not matched or matched.get("status") != "complete":
        write_json(sequence_path, {
            "status": "running_matched_transformer",
            "validation_split_sha256": validation_hash,
            "updated_at": time.time(),
        })
        run_comparison(
            transformer_config,
            only=["matched_transformer"],
            expected_validation_hash=validation_hash,
        )
        matched = _read_completed(
            transformer_config, "matched_transformer", validation_hash
        )
    else:
        _read_completed(transformer_config, "matched_transformer", validation_hash)
    matched_mse = float(matched["best_checkpoint_metrics"]["masked_cartesian_mse"])

    selection_path = os.path.join(
        os.path.dirname(radio_config.get("comparison.output_dir")),
        "polar-mamba-lr-pilot",
        "lr-selection.json",
    )
    selection = load_result(selection_path)
    if selection is None:
        write_json(sequence_path, {
            "status": "running_lr_pilot",
            "validation_split_sha256": validation_hash,
            "medium_masked_cartesian_mse": medium_mse,
            "matched_masked_cartesian_mse": matched_mse,
            "updated_at": time.time(),
        })
        selection = _run_lr_pilot(radio_config, validation_hash, sequence_path)

    radio_config = copy.deepcopy(radio_config)
    radio_config.set("training.lr", float(selection["selected_lr"]))
    _archive_incompatible_zero_step_result(radio_config)
    radio_spec = _specification(radio_config, "radiomamba")
    radio_output = radio_config.get("comparison.output_dir")
    radio_result = load_result(os.path.join(
        radio_output, "radiomamba", "result.json"
    ))
    if not radio_result or radio_result.get("status") != "complete":
        write_json(sequence_path, {
            "status": "running_radiomamba",
            "selected_lr": selection["selected_lr"],
            "validation_split_sha256": validation_hash,
            "updated_at": time.time(),
        })
        run_comparison(
            radio_config,
            only=["radiomamba"],
            expected_validation_hash=validation_hash,
        )
        radio_result = _read_completed(
            radio_config, "radiomamba", validation_hash
        )
    else:
        _read_completed(radio_config, "radiomamba", validation_hash)
    radio_mse = float(
        radio_result["best_checkpoint_metrics"]["masked_cartesian_mse"]
    )

    should_train_double = min(medium_mse, matched_mse) > radio_mse
    summary = {
        "validation_split_sha256": validation_hash,
        "selected_radiomamba_lr": selection["selected_lr"],
        "radio_lr_pilot": selection,
        "masked_cartesian_mse": {
            "medium_transformer": medium_mse,
            "matched_transformer": matched_mse,
            "radiomamba": radio_mse,
        },
        "double_transformer_gate": "train" if should_train_double else "skip",
        "gate_rule": (
            "Train double Transformer only if both medium and matched "
            "Transformers have worse best masked Cartesian MSE than RadioMamba."
        ),
        "updated_at": time.time(),
    }
    write_json(sequence_path, {
        **summary,
        "status": "running_double_transformer" if should_train_double else "complete",
    })
    if should_train_double:
        run_comparison(
            transformer_config,
            only=["double_transformer"],
            expected_validation_hash=validation_hash,
        )
        double = _read_completed(
            transformer_config, "double_transformer", validation_hash
        )
        summary["masked_cartesian_mse"]["double_transformer"] = float(
            double["best_checkpoint_metrics"]["masked_cartesian_mse"]
        )
    write_json(sequence_path, {**summary, "status": "complete"})
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--medium-config", required=True)
    parser.add_argument("--transformer-config", required=True)
    parser.add_argument("--radio-config", required=True)
    args = parser.parse_args()
    run_sequence(
        get_config(args.medium_config),
        get_config(args.transformer_config),
        get_config(args.radio_config),
    )
