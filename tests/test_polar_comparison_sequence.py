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
from run_polar_comparison_sequence import run_sequence
from run_polar_radiomamba_comparison import config_signature, run_config
from run_polar_hybrid_experiments import write_json


class PolarComparisonSequenceTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.hash = "validation-split-hash"
        self.radio = Config(
            data={"input_dir": "dataset"},
            training={"seed": 42, "batch_size": 2},
            comparison={
                "output_dir": str(self.root / "radio"),
                "max_optimizer_steps": 100,
                "runs": [
                    {"id": "medium_transformer", "model": {"name": "medium"}},
                    {"id": "radiomamba", "model": {"name": "mamba"}},
                ],
            },
        )
        self.transformer = copy.deepcopy(self.radio)
        self.transformer.set("comparison.output_dir", str(self.root / "transformer"))
        self.transformer.set("comparison.runs", [
            {"id": "matched_transformer", "model": {"name": "matched"}},
            {"id": "double_transformer", "model": {"name": "double"}},
        ])
        self.write_result(self.radio, "medium_transformer", 0.4)

    def write_result(self, config, run_id, mse, status="complete", split=None):
        specification = next(
            item for item in config.get("comparison.runs") if item["id"] == run_id
        )
        write_json(str(
            Path(config.get("comparison.output_dir")) / run_id / "result.json"
        ), {
            "status": status,
            "config_signature": config_signature(run_config(config, specification)),
            "validation_split_sha256": split or self.hash,
            "best_checkpoint_metrics": {"masked_cartesian_mse": mse},
        })

    def mock_run_comparison(self, config, only=None, expected_validation_hash=None):
        self.assertEqual(expected_validation_hash, self.hash)
        if only == ["matched_transformer"]:
            self.write_result(config, "matched_transformer", 0.3)
        elif only == ["radiomamba"]:
            self.write_result(config, "radiomamba", 0.35)
        elif only == ["double_transformer"]:
            self.write_result(config, "double_transformer", 0.2)
        else:
            self.fail(f"Unexpected run selection: {only}")

    def test_sequence_runs_matched_then_radio_skips_double_if_either_wins(self):
        with patch(
            "run_polar_comparison_sequence.run_comparison",
            side_effect=self.mock_run_comparison,
        ) as run:
            result = run_sequence(self.transformer, self.radio)
        self.assertEqual(
            [call.kwargs["only"] for call in run.call_args_list],
            [["matched_transformer"], ["radiomamba"]],
        )
        self.assertEqual(result["double_transformer_gate"], "skip")
        self.assertEqual(result["masked_cartesian_mse"]["matched_transformer"], 0.3)
        sequence = json.loads(
            (self.root / "transformer" / "sequence.json").read_text()
        )
        self.assertEqual(sequence["status"], "complete")

    def test_sequence_trains_double_only_when_both_are_worse_than_radio(self):
        self.write_result(self.transformer, "matched_transformer", 0.5)
        with patch(
            "run_polar_comparison_sequence.run_comparison",
            side_effect=self.mock_run_comparison,
        ) as run:
            result = run_sequence(self.transformer, self.radio)
        self.assertEqual(
            [call.kwargs["only"] for call in run.call_args_list],
            [["radiomamba"], ["double_transformer"]],
        )
        self.assertEqual(result["double_transformer_gate"], "train")
        self.assertEqual(result["masked_cartesian_mse"]["double_transformer"], 0.2)

    def test_sequence_rejects_incompatible_split(self):
        self.write_result(
            self.transformer, "matched_transformer", 0.3, split="wrong"
        )
        with patch(
            "run_polar_comparison_sequence.run_comparison"
        ) as run:
            with self.assertRaisesRegex(ValueError, "validation split mismatch"):
                run_sequence(self.transformer, self.radio)
        run.assert_not_called()

    def test_sequence_rejects_protocol_mismatch(self):
        self.transformer.set("training.batch_size", 4)
        with patch(
            "run_polar_comparison_sequence.run_comparison"
        ) as run:
            with self.assertRaisesRegex(ValueError, "training configurations differ"):
                run_sequence(self.transformer, self.radio)
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
