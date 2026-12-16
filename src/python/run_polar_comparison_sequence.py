"""Run matched Transformer, RadioMamba, and a gated double-size Transformer."""

import argparse
import json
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


def _completed_result(config, run_id):
    path = os.path.join(
        config.get("comparison.output_dir"), run_id, "result.json"
    )
    result = load_result(path)
    if result is None or result.get("status") != "complete":
        raise ValueError(f"{run_id}: expected a completed training result")
    return result


def _validate_result(config, specification, result, validation_hash):
    expected_signature = config_signature(run_config(config, specification))
    if result.get("config_signature") != expected_signature:
        raise ValueError(f"{specification['id']}: configuration mismatch")
    if result.get("validation_split_sha256") != validation_hash:
        raise ValueError(f"{specification['id']}: validation split mismatch")
    metrics = result.get("best_checkpoint_metrics")
    if not metrics or "masked_cartesian_mse" not in metrics:
        raise ValueError(f"{specification['id']}: final Cartesian metric missing")
    return float(metrics["masked_cartesian_mse"])


def _specification(config, run_id):
    matches = [
        item for item in config.get("comparison.runs")
        if item.get("id") == run_id
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {run_id!r} run specification")
    return matches[0]


def _validate_shared_protocol(transformer_config, radio_config):
    for section in ("data", "training"):
        if transformer_config.get(section) != radio_config.get(section):
            raise ValueError(f"Comparison {section} configurations differ")
    for key, value in transformer_config.get("comparison").items():
        if key not in ("output_dir", "runs") and (
            radio_config.get(f"comparison.{key}") != value
        ):
            raise ValueError(f"Comparison stopping protocol differs at {key}")


def run_sequence(transformer_config, radio_config):
    _validate_shared_protocol(transformer_config, radio_config)
    transformer_ids = {
        item["id"] for item in transformer_config.get("comparison.runs")
    }
    if not {"matched_transformer", "double_transformer"} <= transformer_ids:
        raise ValueError("Transformer config must include matched and double runs")
    medium_spec = _specification(radio_config, "medium_transformer")
    medium = _completed_result(radio_config, "medium_transformer")
    validation_hash = medium.get("validation_split_sha256")
    if not validation_hash:
        raise ValueError("Completed medium run has no validation split hash")
    medium_mse = _validate_result(
        radio_config, medium_spec, medium, validation_hash
    )

    transformer_output = transformer_config.get("comparison.output_dir")
    sequence_path = os.path.join(transformer_output, "sequence.json")
    legacy_queue_path = os.path.join(transformer_output, "queue.json")
    if os.path.exists(legacy_queue_path):
        write_json(legacy_queue_path, {
            "status": "superseded",
            "reason": "Replaced by medium -> matched -> RadioMamba sequence",
            "updated_at": time.time(),
        })

    matched_spec = _specification(transformer_config, "matched_transformer")
    matched_result = load_result(os.path.join(
        transformer_output, "matched_transformer", "result.json"
    ))
    if matched_result and matched_result.get("status") == "complete":
        matched_mse = _validate_result(
            transformer_config, matched_spec, matched_result, validation_hash
        )
    else:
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
        matched_result = _completed_result(
            transformer_config, "matched_transformer"
        )
        matched_mse = _validate_result(
            transformer_config, matched_spec, matched_result, validation_hash
        )

    radio_spec = _specification(radio_config, "radiomamba")
    radio_result = load_result(os.path.join(
        radio_config.get("comparison.output_dir"), "radiomamba", "result.json"
    ))
    if radio_result and radio_result.get("status") == "complete":
        radio_mse = _validate_result(
            radio_config, radio_spec, radio_result, validation_hash
        )
    else:
        write_json(sequence_path, {
            "status": "running_radiomamba",
            "validation_split_sha256": validation_hash,
            "medium_masked_cartesian_mse": medium_mse,
            "matched_masked_cartesian_mse": matched_mse,
            "updated_at": time.time(),
        })
        run_comparison(
            radio_config,
            only=["radiomamba"],
            expected_validation_hash=validation_hash,
        )
        radio_result = _completed_result(radio_config, "radiomamba")
        radio_mse = _validate_result(
            radio_config, radio_spec, radio_result, validation_hash
        )

    transformer_best = min(medium_mse, matched_mse)
    should_train_double = transformer_best > radio_mse
    summary = {
        "validation_split_sha256": validation_hash,
        "masked_cartesian_mse": {
            "medium_transformer": medium_mse,
            "matched_transformer": matched_mse,
            "radiomamba": radio_mse,
        },
        "double_transformer_gate": (
            "train" if should_train_double else "skip"
        ),
        "gate_rule": (
            "Train double Transformer only if both medium and matched "
            "Transformers have worse masked Cartesian MSE than RadioMamba."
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
        double_result = _completed_result(
            transformer_config, "double_transformer"
        )
        summary["masked_cartesian_mse"]["double_transformer"] = (
            _validate_result(
                transformer_config,
                _specification(transformer_config, "double_transformer"),
                double_result,
                validation_hash,
            )
        )
    write_json(sequence_path, {
        **summary,
        "status": "complete",
    })
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transformer-config", required=True)
    parser.add_argument("--radio-config", required=True)
    args = parser.parse_args()
    run_sequence(
        get_config(args.transformer_config),
        get_config(args.radio_config),
    )
