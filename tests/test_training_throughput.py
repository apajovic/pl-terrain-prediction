from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "python"))

from config import Config
from data.dataloader import get_dataloaders
from train import TerrainRegressionLoss, train_one_epoch, validate


class TrainingThroughputTest(unittest.TestCase):
    def test_loss_and_components_keep_batch_and_sample_weighting(self):
        inputs = torch.arange(5, dtype=torch.float32).reshape(5, 1) / 5
        targets = inputs.square()
        loader = DataLoader(TensorDataset(inputs, targets), batch_size=2)
        model = torch.nn.Linear(1, 1)
        criterion = TerrainRegressionLoss(l1_weight=0.1)
        expected_loss = 0.0
        expected_components = {}
        for batch_inputs, batch_targets in loader:
            components = criterion(
                model(batch_inputs), batch_targets, return_components=True
            )
            expected_loss += components["total"].item()
            for name, value in components.items():
                expected_components[name] = (
                    expected_components.get(name, 0.0)
                    + value.item() * len(batch_inputs)
                )
        result = train_one_epoch(
            model, loader, criterion,
            torch.optim.SGD(model.parameters(), lr=0.0),
            torch.device("cpu"), grad_accum_steps=2, return_details=True,
        )
        self.assertAlmostEqual(result["loss"], expected_loss / len(loader))
        self.assertEqual(result["global_optimizer_step"], 2)
        for name, value in expected_components.items():
            self.assertAlmostEqual(result["components"][name], value / len(inputs))
        scalar_result = train_one_epoch(
            model, loader, criterion,
            torch.optim.SGD(model.parameters(), lr=0.0),
            torch.device("cpu"),
        )
        self.assertAlmostEqual(scalar_result, result["loss"])

    def test_exact_validation_wraps_once_and_preserves_pixel_weighting(self):
        outputs = torch.arange(75, dtype=torch.float32).reshape(5, 1, 3, 5) / 75
        criterion = TerrainRegressionLoss(
            polar_weight=0.0, cartesian_weight=0.5,
            cartesian_output_size=(6, 6),
        )
        targets = criterion.polar_to_cartesian(outputs).detach()
        targets = targets + torch.arange(1, 6).reshape(5, 1, 1, 1)
        masks = torch.ones_like(targets)
        masks[0, :, :3] = 0
        masks[1, :, :4] = 0
        mask = masks * criterion.polar_to_cartesian.circle_mask
        expected = (
            ((criterion.polar_to_cartesian(outputs) - targets).square() * mask)
            .double().sum() / mask.double().sum()
        ).item() * criterion.cartesian_weight
        dataset = TensorDataset(outputs, torch.zeros_like(outputs), targets, masks)
        for batch_size in (1, 2, 4):
            loader = DataLoader(dataset, batch_size=batch_size)
            with patch.object(
                criterion.polar_to_cartesian, "forward",
                wraps=criterion.polar_to_cartesian.forward,
            ) as wrapping, patch.object(
                criterion, "forward", side_effect=AssertionError("Duplicate loss")
            ):
                value, predictions = validate(
                    torch.nn.Identity(), loader, criterion, torch.device("cpu"),
                    collect_predictions=True,
                )
            self.assertAlmostEqual(value, expected, places=7)
            self.assertEqual(wrapping.call_count, len(loader))
            torch.testing.assert_close(predictions, outputs)

    def test_exact_validation_requires_cartesian_targets(self):
        loader = DataLoader(TensorDataset(torch.zeros(2, 1, 3, 5),
                                         torch.zeros(2, 1, 3, 5)))
        criterion = TerrainRegressionLoss(polar_weight=0.0, cartesian_weight=1.0)
        with self.assertRaisesRegex(ValueError, "Cartesian targets and masks"):
            validate(torch.nn.Identity(), loader, criterion, torch.device("cpu"))

    def test_generic_validation_keeps_mean_of_batches(self):
        inputs = torch.arange(5, dtype=torch.float32).reshape(5, 1)
        targets = torch.zeros_like(inputs)
        loader = DataLoader(TensorDataset(inputs, targets), batch_size=2)
        criterion = torch.nn.MSELoss()
        expected = sum(criterion(x, y).item() for x, y in loader) / len(loader)
        value, predictions = validate(
            torch.nn.Identity(), loader, criterion, torch.device("cpu")
        )
        self.assertEqual(value, expected)
        self.assertIsNone(predictions)

    def test_validation_batch_size_is_independent_and_split_is_unchanged(self):
        dataset = TensorDataset(torch.arange(10), torch.arange(10))
        config = Config(training={
            "batch_size": 2, "val_split": 0.3, "num_workers": 0, "seed": 42,
        })
        with patch("data.dataloader.ImageToImageDataset", return_value=dataset):
            original_train, original_val = get_dataloaders(config)
            config.set("training.val_batch_size", 4)
            train, val = get_dataloaders(config)
            self.assertEqual(original_val.batch_size, 2)
            self.assertEqual(train.batch_size, 2)
            self.assertEqual(val.batch_size, 4)
            self.assertEqual(train.dataset.indices, original_train.dataset.indices)
            self.assertEqual(val.dataset.indices, original_val.dataset.indices)
            self.assertEqual(sum(len(x) for x, _ in val), 3)
            with patch("torch.distributed.get_world_size", return_value=2), patch(
                "torch.distributed.get_rank", return_value=0
            ):
                ddp_train, ddp_val = get_dataloaders(config, use_ddp=True)
            self.assertEqual(ddp_train.batch_size, 2)
            self.assertEqual(ddp_val.batch_size, 4)
            config.set("training.val_batch_size", 0)
            with self.assertRaisesRegex(ValueError, "val_batch_size must be positive"):
                get_dataloaders(config)


if __name__ == "__main__":
    unittest.main()
