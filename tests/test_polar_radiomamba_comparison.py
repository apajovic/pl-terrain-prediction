import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "python"))

from config import Config, get_config
from models import get_model
from run_polar_radiomamba_comparison import (
    config_signature,
    run_comparison,
    run_config,
)


class PolarRadioMambaComparisonTest(unittest.TestCase):
    def test_factory_honors_all_official_dimensions(self):
        config = get_config(str(ROOT / "configs/polar-radiomamba-comparison.json"))
        specification = config.get("comparison.runs")[1]
        model_config = run_config(config, specification)
        with patch("models.mamba.RadioMambaNet", autospec=True) as constructor:
            get_model(model_config)
        constructor.assert_called_once_with(
            in_channels=1,
            out_channels=1,
            dims=[48, 96, 192, 384],
            depths=[2, 3, 4, 2],
            ssm_d_state=32,
            ssm_d_conv=4,
            ssm_expand=2,
        )

    def test_factory_preserves_existing_defaults(self):
        with patch("models.mamba.RadioMambaNet", autospec=True) as constructor:
            get_model(Config(model={"name": "mamba", "params": {"input_channels": 1}}))
        self.assertEqual(constructor.call_args.kwargs["dims"], [32, 64, 128, 256])
        self.assertEqual(constructor.call_args.kwargs["ssm_d_state"], 16)

    def test_full_training_and_interrupted_resume(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for directory in ("input", "target", "cartesian", "mask"):
                (root / directory).mkdir()
            rng = np.random.default_rng(42)
            for index in range(12):
                name = f"{index:02d}.png"
                for directory in ("input", "target", "cartesian"):
                    array = rng.integers(0, 256, (8, 8), dtype=np.uint8)
                    Image.fromarray(array).save(root / directory / name)
                Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(
                    root / "mask" / name
                )
            config = Config(
                data={
                    "input_dir": str(root / "input"),
                    "target_dir": str(root / "target"),
                    "cartesian_target_dir": str(root / "cartesian"),
                    "cartesian_mask_dir": str(root / "mask"),
                    "polar_height": 8, "polar_width": 8,
                    "cartesian_height": 8, "cartesian_width": 8,
                },
                training={
                    "seed": 42, "device": "cpu", "batch_size": 2,
                    "grad_accum_steps": 1, "optimizer": "adamw",
                    "lr": 0.001, "weight_decay": 0.0, "val_split": 0.25,
                    "grad_clip_norm": 1.0, "num_workers": 0,
                    "loss": {"polar_weight": 1.0, "cartesian_weight": 0.5},
                },
                comparison={
                    "output_dir": str(root / "output"),
                    "max_optimizer_steps": 4, "validation_interval_steps": 2,
                    "lr_patience": 1, "lr_factor": 0.5, "min_lr": 1e-6,
                    "early_stopping_patience": 5,
                    "runs": [
                        {"id": "first", "model": {"name": "test"}},
                        {"id": "second", "model": {"name": "test"}},
                    ],
                },
            )
            make_model = lambda _: torch.nn.Conv2d(1, 1, kernel_size=1)
            import run_polar_radiomamba_comparison as comparison
            original_save = comparison.save_training_checkpoint
            interrupted = False

            def interrupt_after_checkpoint(*args, **kwargs):
                nonlocal interrupted
                original_save(*args, **kwargs)
                if not interrupted:
                    interrupted = True
                    raise InterruptedError("Simulated interruption after atomic checkpoint")

            with contextlib.redirect_stdout(io.StringIO()), patch.object(
                comparison, "get_model", side_effect=make_model
            ):
                with patch.object(
                    comparison, "save_training_checkpoint",
                    side_effect=interrupt_after_checkpoint,
                ):
                    with self.assertRaises(InterruptedError):
                        run_comparison(config)
                resumed = run_comparison(config)
                self.assertEqual(len(resumed), 2)
                for result in resumed:
                    self.assertEqual(result["status"], "complete")
                    self.assertEqual(result["completed_optimizer_steps"], 4)
                    self.assertEqual([row["step"] for row in result["history"]], [2, 4])
                    self.assertEqual(result["best_checkpoint_metrics"]["validation_samples"], 3)
                self.assertEqual(
                    resumed[0]["validation_split_sha256"],
                    resumed[1]["validation_split_sha256"],
                )
                # An uninterrupted same-seed run has identical training history.
                baseline = copy.deepcopy(config)
                baseline.set("comparison.output_dir", str(root / "baseline"))
                baseline_result = run_comparison(baseline, only=["first"])[0]
                self.assertEqual(resumed[0]["history"], baseline_result["history"])
                self.assertEqual(run_comparison(config), resumed)
                with self.assertRaisesRegex(ValueError, "predecessor validation split"):
                    run_comparison(config, expected_validation_hash="different")
                baseline.set("comparison.output_dir", str(root / "wrong_split"))
                with self.assertRaisesRegex(ValueError, "predecessor validation split"):
                    run_comparison(baseline, expected_validation_hash="different")
                changed = copy.deepcopy(config)
                changed.set("training.lr", 0.002)
                with self.assertRaisesRegex(ValueError, "different config"):
                    run_comparison(changed)
                plateau = copy.deepcopy(config)
                plateau.set("comparison.output_dir", str(root / "plateau"))
                plateau.set("comparison.max_optimizer_steps", None)
                plateau.set("comparison.early_stopping_patience", 2)
                with patch.object(comparison, "validate", return_value=(0.25, None)):
                    plateau_result = run_comparison(plateau, only=["first"])[0]
                self.assertEqual(plateau_result["status"], "complete")
                self.assertEqual(plateau_result["stop_reason"], "early_stopping")
                self.assertEqual(plateau_result["completed_optimizer_steps"], 6)
                self.assertEqual(plateau_result["checks_without_improvement"], 2)
            summary = json.loads((root / "output" / "summary.json").read_text())
            self.assertEqual(len(summary["results"]), 2)

    def test_config_isolation(self):
        config = get_config(str(ROOT / "configs/polar-radiomamba-comparison.json"))
        original = config_signature(config)
        specifications = config.get("comparison.runs")
        first = run_config(config, specifications[0])
        second = run_config(config, specifications[1])
        self.assertNotEqual(first.get("model.name"), second.get("model.name"))
        self.assertEqual(config_signature(config), original)
        self.assertEqual(first.get("data"), second.get("data"))
        self.assertEqual(first.get("training.batch_size"), second.get("training.batch_size"))

    def test_full_scale_capacity_and_protocol(self):
        original = get_config(str(ROOT / "configs/polar-radiomamba-comparison.json"))
        scaled = get_config(str(ROOT / "configs/polar-transformer-full-scales.json"))
        for section in ("data", "training"):
            self.assertEqual(original.get(section), scaled.get(section))
        for key, value in original.get("comparison").items():
            if key not in ("output_dir", "runs"):
                self.assertEqual(value, scaled.get(f"comparison.{key}"))
        self.assertNotEqual(
            original.get("comparison.output_dir"), scaled.get("comparison.output_dir")
        )
        for specification, expected in zip(
            scaled.get("comparison.runs"), (8526493, 16958521), strict=True
        ):
            model = get_model(run_config(scaled, specification))
            self.assertEqual(sum(p.numel() for p in model.parameters()), expected)
            del model

    def test_medium_continuation_preserves_training_without_step_cap(self):
        original = get_config(str(ROOT / "configs/polar-radiomamba-comparison.json"))
        continued = get_config(str(ROOT / "configs/polar-medium-transformer-continuation.json"))
        self.assertEqual(continued.get("data"), original.get("data"))
        self.assertEqual(continued.get("training"), original.get("training"))
        self.assertEqual(
            continued.get("comparison.runs"), [original.get("comparison.runs")[0]]
        )
        self.assertIsNone(continued.get("comparison.max_optimizer_steps"))
        self.assertEqual(continued.get("comparison.early_stopping_patience"), 15)
        self.assertNotEqual(
            continued.get("comparison.output_dir"), original.get("comparison.output_dir")
        )


if __name__ == "__main__":
    unittest.main()
