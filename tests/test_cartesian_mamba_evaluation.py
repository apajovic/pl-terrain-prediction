import json
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, Subset, TensorDataset


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/python"))

from config import Config
from evaluate_cartesian_mamba import (
    align_validation_split, circle_mask, evaluate, evaluate_loader, load_weights,
)


class CartesianMambaEvaluationTest(unittest.TestCase):
    def test_reference_split_uses_filenames_not_cartesian_sort_order(self):
        cartesian = TensorDataset(torch.arange(4))
        cartesian.input_filenames = ["1.png", "10.png", "1_flipped.png", "2.png"]
        polar = TensorDataset(torch.arange(4))
        polar.input_filenames = [
            "10_unwrap.png", "1_flipped_unwrap.png", "1_unwrap.png", "2_unwrap.png"
        ]
        reference_loader = DataLoader(Subset(polar, [2, 0, 1]))
        loader = DataLoader(Subset(cartesian, [2, 0, 1]))
        reference = {"validation_split_sha256": hashlib.sha256(
            "\n".join(polar.input_filenames[index] for index in [2, 0, 1]).encode()
        ).hexdigest()}
        names = align_validation_split(loader, reference_loader, reference)
        self.assertEqual(names, ["1.png", "10.png", "1_flipped.png"])
        self.assertEqual(loader.dataset.indices, [0, 1, 2])
        with self.assertRaisesRegex(ValueError, "saved validation split"):
            align_validation_split(loader, reference_loader, {"validation_split_sha256": "wrong"})
        cartesian.input_filenames[0] = "missing.png"
        with self.assertRaisesRegex(ValueError, "missing Cartesian images"):
            align_validation_split(loader, reference_loader, reference)

    def test_strict_checkpoint_loading_and_lightning_prefix(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "weights.pt"
            model = torch.nn.Conv2d(1, 1, 1)
            expected = {key: value.clone() for key, value in model.state_dict().items()}
            for state in (
                expected, {"model_state": expected},
                {"state_dict": {"model." + key: value for key, value in expected.items()}},
            ):
                torch.save(state, path)
                restored = torch.nn.Conv2d(1, 1, 1)
                load_weights(restored, path)
                for key, value in expected.items():
                    torch.testing.assert_close(restored.state_dict()[key], value)
            with self.assertRaises(RuntimeError):
                load_weights(torch.nn.Conv2d(3, 1, 1), path)

    def test_pixel_metrics_are_partition_invariant_without_wrapping(self):
        inputs = torch.arange(5 * 36).float().reshape(5, 1, 6, 6) / 100
        targets = inputs + torch.arange(1, 6).reshape(5, 1, 1, 1)
        outdoor = torch.ones_like(inputs)
        outdoor[0, :, :4] = 0
        dataset = TensorDataset(inputs, targets, targets, outdoor)
        expected = {}
        errors = (inputs - targets).square()
        for name, mask in zip(
            ("all_pixels", "outdoor", "masked_cartesian"),
            (torch.ones_like(outdoor), outdoor, outdoor * circle_mask(6, 6, "cpu")),
        ):
            expected[name] = (errors * mask).double().sum() / mask.double().sum()
        for batch_size in (1, 2, 4):
            metrics = evaluate_loader(
                torch.nn.Identity(), DataLoader(dataset, batch_size=batch_size),
                torch.device("cpu"),
            )
            self.assertEqual(metrics["samples"], 5)
            for name, value in expected.items():
                self.assertAlmostEqual(metrics[name]["mse"], value.item(), places=7)
                self.assertAlmostEqual(
                    metrics[name]["rmse_db"], value.sqrt().item() * 87, places=7
                )

    def test_missing_checkpoint_refuses_random_initialization(self):
        with patch("evaluate_cartesian_mamba.get_model") as constructor:
            with self.assertRaises(FileNotFoundError):
                evaluate(Config(evaluation={"model_path": "does-not-exist.pth"}))
            constructor.assert_not_called()

    def test_nonfinite_and_empty_evaluation_fail(self):
        for inputs in (torch.full((1, 1, 4, 4), float("nan")),
                       torch.ones(0, 1, 4, 4)):
            dataset = TensorDataset(inputs, inputs, inputs, torch.ones_like(inputs))
            with self.assertRaisesRegex(ValueError, "nonfinite|no samples"):
                evaluate_loader(
                    torch.nn.Identity(), DataLoader(dataset), torch.device("cpu")
                )

    def test_original_and_legacy_configs_keep_distinct_architectures(self):
        with open(ROOT / "configs/radiomamba-original-cartesian.json") as handle:
            original = json.load(handle)
        with open(ROOT / "configs/mamba-legacy-cartesian-evaluation.json") as handle:
            legacy = json.load(handle)
        self.assertEqual(original["model"]["params"]["input_channels"], 3)
        self.assertEqual(original["model"]["params"]["depths"], [2, 3, 4, 2])
        self.assertEqual(original["data"]["input_dirs"][0],
                         original["data"]["input_dirs"][2])
        self.assertEqual(legacy["model"]["params"]["input_channels"], 1)
        self.assertEqual(legacy["model"]["params"]["depths"], [2, 2, 2, 2])
        self.assertTrue(original["data"]["skip_preprocess"])
        self.assertTrue(legacy["data"]["skip_preprocess"])


if __name__ == "__main__":
    unittest.main()
