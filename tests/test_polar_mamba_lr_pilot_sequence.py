import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "python"))

from config import Config
from run_polar_hybrid_experiments import write_json
from run_polar_mamba_lr_pilot_sequence import (
    PILOT_LRS,
    _run_lr_pilot,
    run_sequence,
)
from run_polar_radiomamba_comparison import config_signature, run_config


class PolarMambaLRPilotSequenceTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.validation_hash = "shared-validation-hash"
        self.medium = Config(
            data={"input_dir": "dataset"},
            training={"seed": 42, "lr": 0.0004},
            comparison={
                "output_dir": str(root / "radio"),
                "max_optimizer_steps": 100000,
                "validation_interval_steps": 1000,
                "lr_patience": 5,
                "lr_factor": 0.5,
                "min_lr": 2e-6,
                "early_stopping_patience": 15,
                "runs": [
                    {"id": "medium_transformer", "model": {"name": "medium"}},
                    {"id": "radiomamba", "model": {"name": "mamba"}},
                ],
            },
        )
        self.transformer = copy.deepcopy(self.medium)
        self.transformer.set("comparison.output_dir", str(root / "transformer"))
        self.transformer.set("comparison.runs", [
            {"id": "matched_transformer", "model": {"name": "matched"}},
            {"id": "double_transformer", "model": {"name": "double"}},
        ])
        self.radio = copy.deepcopy(self.medium)
        self.write_result(self.medium, "medium_transformer", 0.4)
        self.write_result(self.transformer, "matched_transformer", 0.3)

    def write_result(
        self, config, run_id, mse, status="complete", steps=100000, lr=None
    ):
        spec = next(
            item for item in config.get("comparison.runs") if item["id"] == run_id
        )
        run_config_value = run_config(config, spec)
        if lr is not None:
            run_config_value.set("training.lr", lr)
        output = Path(config.get("comparison.output_dir")) / run_id
        write_json(str(output / "config.json"), run_config_value.as_dict())
        write_json(str(output / "result.json"), {
            "status": status,
            "config_signature": config_signature(run_config_value),
            "validation_split_sha256": self.validation_hash,
            "parameters": 100,
            "completed_optimizer_steps": steps,
            "history": [{"step": steps, "train_loss": 0.01}],
            "best_checkpoint_metrics": {"masked_cartesian_mse": mse},
        })

    def pilot_selection(self, _, validation_hash, sequence_path):
        self.assertEqual(validation_hash, self.validation_hash)
        return {
            "selected_lr": 0.0008,
            "candidates": [
                {"learning_rate": 0.0004, "masked_cartesian_mse": 0.5},
                {"learning_rate": 0.0008, "masked_cartesian_mse": 0.4},
            ],
        }

    def train_full_model(self, config, only=None, expected_validation_hash=None):
        self.assertEqual(only, ["radiomamba"])
        self.assertEqual(expected_validation_hash, self.validation_hash)
        self.assertEqual(config.get("training.lr"), 0.0008)
        self.write_result(
            config, "radiomamba", 0.35, steps=100000, lr=0.0008
        )

    def test_pilots_and_trains_mamba_at_selected_lr(self):
        with patch(
            "run_polar_mamba_lr_pilot_sequence._run_lr_pilot",
            side_effect=self.pilot_selection,
        ) as pilot, patch(
            "run_polar_mamba_lr_pilot_sequence.run_comparison",
            side_effect=self.train_full_model,
        ) as train:
            result = run_sequence(self.medium, self.transformer, self.radio)
        pilot.assert_called_once()
        train.assert_called_once()
        self.assertEqual(result["selected_radiomamba_lr"], 0.0008)
        self.assertEqual(result["double_transformer_gate"], "skip")
        sequence = json.loads(
            (
                Path(self.transformer.get("comparison.output_dir"))
                / "sequence.json"
            ).read_text()
        )
        self.assertEqual(sequence["status"], "complete")

    def test_archives_step_zero_result_when_lr_signature_changes(self):
        self.write_result(
            self.radio, "radiomamba", 0.4,
            status="running", steps=0, lr=0.0004,
        )
        with patch(
            "run_polar_mamba_lr_pilot_sequence._run_lr_pilot",
            side_effect=self.pilot_selection,
        ), patch(
            "run_polar_mamba_lr_pilot_sequence.run_comparison",
            side_effect=self.train_full_model,
        ):
            run_sequence(self.medium, self.transformer, self.radio)
        radio_dir = Path(self.radio.get("comparison.output_dir")) / "radiomamba"
        self.assertTrue((radio_dir / "result.before_lr_pilot.json").is_file())
        self.assertTrue((radio_dir / "config.before_lr_pilot.json").is_file())
        self.assertEqual(
            json.loads((radio_dir / "result.json").read_text())["status"],
            "complete",
        )

    def test_refuses_lr_change_when_radio_has_progress_or_checkpoint(self):
        self.write_result(
            self.radio, "radiomamba", 0.4,
            status="running", steps=10, lr=0.0004,
        )
        radio_dir = Path(self.radio.get("comparison.output_dir")) / "radiomamba"
        (radio_dir / "last.pt").write_bytes(b"checkpoint")
        with patch(
            "run_polar_mamba_lr_pilot_sequence._run_lr_pilot",
            side_effect=self.pilot_selection,
        ), patch(
            "run_polar_mamba_lr_pilot_sequence.run_comparison"
        ) as train:
            with self.assertRaisesRegex(ValueError, "progress or a checkpoint"):
                run_sequence(self.medium, self.transformer, self.radio)
        train.assert_not_called()

    def test_rejects_protocol_changes_beyond_learning_rate(self):
        self.radio.set("training.batch_size", 8)
        with self.assertRaisesRegex(ValueError, "beyond the allowed LR override"):
            run_sequence(self.medium, self.transformer, self.radio)

    def test_expanded_pilot_rejects_worse_high_rate(self):
        tested_rates = []

        def run_pilot(config, only, expected_validation_hash):
            self.assertEqual(expected_validation_hash, self.validation_hash)
            rate = config.get("training.lr")
            tested_rates.append(rate)
            self.write_result(
                config, "radiomamba",
                0.6 if rate == 0.0024 else 0.5,
                steps=200,
            )

        sequence_path = str(
            Path(self.transformer.get("comparison.output_dir")) / "sequence.json"
        )
        with patch(
            "run_polar_mamba_lr_pilot_sequence.run_comparison",
            side_effect=run_pilot,
        ):
            selection = _run_lr_pilot(
                self.radio, self.validation_hash, sequence_path
            )
        self.assertEqual(tuple(tested_rates), PILOT_LRS)
        self.assertEqual(len(tested_rates), 6)
        self.assertEqual(selection["selected_lr"], 0.0016)


if __name__ == "__main__":
    unittest.main()
