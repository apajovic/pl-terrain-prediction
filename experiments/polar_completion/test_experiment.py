"""Synthetic correctness checks only: no optimizer steps or training runs."""

import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from . import cli
from .data import CompletionDataset, discover_pairs, make_manifest, scene_group, validate_manifest
from .diagnose_completion import ErrorStatistics, StageStatistics
from .geometry import PolarGeometry, centered_crop
from .model import PolarCompletionNet
from .objective import CartesianMetrics, baseline_predictions, completion_loss, reconstruct


def small_config(root):
    config = json.loads(cli.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    for key in ("terrain_dir", "target_dir", "transmitter_dir"):
        directory = root / key
        directory.mkdir()
        config["data"][key] = str(directory)
    config["data"].update(canonical_side=32, angles=32, distance_scale=16.0)
    config["task"].update(
        train_inner_side=8, train_outer_side=16,
        transfer_inner_side=16, transfer_outer_side=32,
    )
    config["model"]["base_channels"] = 4
    config["training"].update(
        device="cpu", precision="float32", num_workers=0, epochs=4,
        warmup_epochs=1, minimum_epochs=2,
    )
    config["run_name"] = "synthetic-test"
    yy, xx = np.mgrid[:32, :32]
    target = np.asarray(30 + xx * 2 + yy, dtype=np.uint8)
    antenna = np.zeros((32, 32), dtype=np.uint8)
    antenna[16, 16] = 255
    for group in range(10):
        for suffix in ("", "_rot090"):
            name = f"{group}_1{suffix}.png"
            for key, array in (
                ("terrain_dir", np.zeros((32, 32), dtype=np.uint8)),
                ("target_dir", target), ("transmitter_dir", antenna),
            ):
                Image.fromarray(array).save(Path(config["data"][key]) / name)
    return config


class DiagnosticTests(unittest.TestCase):
    def test_masked_error_statistics_pool_pixels_and_preserve_gain_sign(self):
        statistics = ErrorStatistics()
        statistics.add(torch.tensor([0.25, 0.75, float("nan")]),
                       torch.tensor([0.5, 0.5, 0.0]), torch.tensor([1, 1, 0]))
        statistics.add(torch.tensor([0.75]), torch.tensor([0.5]), torch.tensor([1]))
        result = statistics.result()
        self.assertEqual(result["valid_pixels"], 3)
        self.assertAlmostEqual(result["rmse_db"], 21.75)
        self.assertAlmostEqual(result["mean_gain_error_db"], 7.25)
        self.assertAlmostEqual(result["overprediction_fraction"], 2 / 3)
        self.assertAlmostEqual(result["bias_removed_rmse_db_diagnostic_only"] ** 2,
                               21.75 ** 2 - 7.25 ** 2)
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            statistics.add(torch.tensor([float("nan")]), torch.zeros(1), torch.ones(1))

    def test_gain_buckets_include_the_maximum_encoded_gain(self):
        geometry = PolarGeometry(16, 16)
        statistics = StageStatistics(SimpleNamespace(geometry=geometry, inner_radius=4))
        target = torch.ones(1, 1, 16, 16)
        mask = ((geometry.cart_radius >= 4) & (geometry.cart_radius < 8))[None]
        statistics.add("native", target, {"cart_mask": mask, "cart_target": target})
        result = statistics.result()["native"]
        total = result["annulus"]["valid_pixels"]
        self.assertGreater(total, 0)
        self.assertEqual(result["target_gain_quarter_4"]["valid_pixels"], total)
        self.assertEqual(sum(result[f"target_gain_quarter_{i}"]["valid_pixels"]
                             for i in range(1, 5)), total)
        self.assertEqual(sum(result[f"distance_quarter_{i}"]["valid_pixels"]
                             for i in range(1, 5)), total)


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.names = [f"{g}_{tx}{suffix}.png" for g in range(12)
                      for tx in (1, 2) for suffix in ("", "_flipped", "_rot090")]

    def test_grouped_split_keeps_all_transmitters_and_augmentations_together(self):
        manifest = make_manifest(self.names)
        validate_manifest(manifest, self.names)
        self.assertEqual(manifest, make_manifest(list(reversed(self.names))))
        seen = {}
        for split, names in manifest["splits"].items():
            for name in names:
                group = scene_group(name)
                self.assertEqual(seen.setdefault(group, split), split)

    def test_duplicate_missing_and_leaking_manifests_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            make_manifest(self.names + self.names[:1])
        manifest = make_manifest(self.names)
        manifest["splits"]["train"].pop()
        with self.assertRaisesRegex(ValueError, "partition"):
            validate_manifest(manifest, self.names)
        manifest = make_manifest(self.names)
        left, right = manifest["splits"]["train"], manifest["splits"]["test"]
        left[0], right[0] = right[0], left[0]
        with self.assertRaisesRegex(ValueError, "leakage"):
            validate_manifest(manifest, self.names)


class GeometryTests(unittest.TestCase):
    def test_nested_tasks_keep_identical_radial_spacing_and_fixed_coordinates(self):
        small, large = PolarGeometry(128, 32), PolarGeometry(256, 32)
        self.assertTrue(torch.equal(small.radii, large.radii[:65]))
        a = small.coordinates(32, 1, 128)
        b = large.coordinates(64, 1, 128)
        self.assertTrue(torch.equal(a[0], b[0, :65]))
        self.assertAlmostEqual(float(b[0, -1, 0]), 1.0)
        self.assertAlmostEqual(float(a[0, -1, 0]), 0.5)

    def test_padding_is_marked_invalid_and_never_resizes_pixels(self):
        image = torch.arange(64).reshape(1, 8, 8).float()
        crop, valid = centered_crop(image, 8, (0, 0))
        self.assertTrue(torch.equal(crop[:, 4:, 4:], image[:, :4, :4]))
        self.assertEqual(int(valid.sum()), 16)
        self.assertEqual(float(crop[:, :4].abs().sum()), 0)

    def test_polar_reconstruction_is_periodic_at_angular_seam(self):
        geometry = PolarGeometry(32, 64)
        signal = torch.cos(geometry.theta)[None, None, None].expand(1, 1, 17, -1)
        cartesian = geometry.to_cartesian(signal)
        self.assertAlmostEqual(float(cartesian[0, 0, 16, 24]), 1.0, places=5)
        self.assertAlmostEqual(float(cartesian[0, 0, 16, 8]), -1.0, places=5)
        self.assertAlmostEqual(float(cartesian[0, 0, 15, 24]), float(cartesian[0, 0, 17, 24]), places=5)


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.config = small_config(self.root)
        self.name = "0_1.png"

    def tearDown(self):
        self.temporary.cleanup()

    def source(self, config=None, inner=8, outer=16):
        return CompletionDataset([self.name], (config or self.config)["data"], inner, outer)

    def test_outer_labels_do_not_leak_into_inner_conditioning(self):
        before = self.source()[0]
        target_path = Path(self.config["data"]["target_dir"]) / self.name
        yy, xx = np.mgrid[:32, :32]
        with Image.open(target_path) as image:
            changed = np.array(image, copy=True)
        changed[(yy - 16) ** 2 + (xx - 16) ** 2 >= 4 ** 2] = 240
        Image.fromarray(changed).save(target_path)
        after = self.source()[0]
        self.assertTrue(torch.equal(before["inputs"], after["inputs"]))
        self.assertFalse(torch.equal(before["polar_target"], after["polar_target"]))
        unknown = after["inputs"][2] == 0
        self.assertEqual(float(after["inputs"][1][unknown].abs().sum()), 0)

    def test_cartesian_mask_excludes_center_buildings_and_square_corners(self):
        path = Path(self.config["data"]["terrain_dir"]) / self.name
        terrain = np.zeros((32, 32), dtype=np.uint8)
        terrain[16, 22] = 255
        Image.fromarray(terrain).save(path)
        sample = self.source()[0]
        self.assertEqual(float(sample["cart_mask"][0, 8, 8]), 0)
        self.assertEqual(float(sample["cart_mask"][0, 8, 14]), 0)
        self.assertEqual(float(sample["cart_mask"][0, 0, 0]), 0)
        self.assertEqual(float(sample["cart_mask"][0, 8, 13]), 1)

    def test_prediction_mode_is_strict_and_uses_saved_values_not_oracle(self):
        config = copy.deepcopy(self.config)
        predictions = self.root / "predictions"
        predictions.mkdir()
        config["data"].update(conditioning="predictions", prediction_dir=str(predictions))
        with self.assertRaises(FileNotFoundError):
            self.source(config)[0]
        np.save(predictions / "0_1.npy", np.full((32, 32), 0.7, dtype=np.float32))
        sample = self.source(config)[0]
        known = sample["inputs"][2].bool()
        self.assertTrue(torch.allclose(sample["inputs"][1][known], torch.full_like(sample["inputs"][1][known], 0.7)))
        np.save(predictions / "0_1.npy", np.full((32, 32), np.nan, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            self.source(config)[0]
        np.save(predictions / "0_1.npy", np.ones((32, 32), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "floating-point"):
            self.source(config)[0]

    def test_transfer_requires_its_own_prediction_export(self):
        config = copy.deepcopy(self.config)
        config["data"].update(conditioning="predictions", prediction_dir="unused")
        manifest = {"splits": {"test": [self.name]}}
        with self.assertRaisesRegex(ValueError, "transfer_prediction_dir"):
            cli.dataset(config, manifest, "test", transfer=True)
        config["data"]["transfer_prediction_dir"] = "explicit-larger-context"
        source = cli.dataset(config, manifest, "test", transfer=True)
        self.assertEqual(source.config["prediction_dir"], "explicit-larger-context")
        self.assertEqual(config["data"]["prediction_dir"], "unused")

    def test_pairing_and_transmitter_errors_are_explicit(self):
        missing = Path(self.config["data"]["target_dir"]) / "1_1.png"
        missing.unlink()
        with self.assertRaisesRegex(ValueError, "exact nonempty PNG pairs"):
            discover_pairs(self.config["data"]["terrain_dir"], self.config["data"]["target_dir"])
        antenna = np.zeros((32, 32), dtype=np.uint8)
        Image.fromarray(antenna).save(Path(self.config["data"]["transmitter_dir"]) / self.name)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            self.source()[0]

    def test_loss_backward_and_both_forward_sizes_without_optimizer_steps(self):
        model = PolarCompletionNet(base_channels=4)
        for inner, outer in ((8, 16), (16, 32)):
            with self.subTest(outer=outer):
                source = self.source(inner=inner, outer=outer)
                batch = next(iter(DataLoader(source, batch_size=1)))
                model.zero_grad(set_to_none=True)
                prediction = model(batch["inputs"])
                known = batch["inputs"][:, 2:3].bool()
                self.assertTrue(torch.equal(prediction[known], batch["inputs"][:, 1:2][known]))
                loss, cartesian = completion_loss(prediction, batch, source.geometry, self.config["loss"])
                self.assertTrue(torch.isfinite(loss))
                inner_mask = batch["inner_mask"].bool()
                self.assertTrue(torch.equal(cartesian[inner_mask], batch["inner_cart"][inner_mask]))
                loss.backward()
                for name, parameter in model.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                self.assertGreater(float(model.context.gru.weight_ih_l0.grad.abs().sum()), 0)

    def test_loss_ignores_center_target_when_gradient_term_is_disabled(self):
        source = self.source()
        batch = next(iter(DataLoader(source, batch_size=1)))
        prediction = PolarCompletionNet(base_channels=4)(batch["inputs"])
        settings = {**self.config["loss"], "gradient_weight": 0}
        before, _ = completion_loss(prediction, batch, source.geometry, settings)
        changed = {key: value.clone() if isinstance(value, torch.Tensor) else value for key, value in batch.items()}
        changed["polar_target"][batch["inputs"][:, 2:3].bool()] += 100
        changed["cart_target"][batch["inner_mask"].bool()] += 100
        after, _ = completion_loss(prediction, changed, source.geometry, settings)
        self.assertEqual(float(before.detach()), float(after.detach()))

    def test_terrain_only_ablation_does_not_encode_inner_values(self):
        sample = self.source()[0]
        inputs = sample["inputs"][None]
        changed = inputs.clone()
        changed[:, 1:2] += 5 * changed[:, 2:3]
        model = PolarCompletionNet(base_channels=4, use_inner_prediction=False).eval()
        unknown = inputs[:, 2:3] == 0
        with torch.no_grad():
            self.assertTrue(torch.equal(model(inputs)[unknown], model(changed)[unknown]))

    def test_unmasked_unknown_input_values_are_ignored_by_model(self):
        inputs = self.source()[0]["inputs"][None]
        changed = inputs.clone()
        changed[:, 1:2] += 1000 * (1 - changed[:, 2:3])
        model = PolarCompletionNet(base_channels=4).eval()
        with torch.no_grad():
            self.assertTrue(torch.equal(model(inputs), model(changed)))

    def test_prepare_inspect_and_frozen_evaluate_do_not_train(self):
        with patch.object(cli, "EXPERIMENT", self.root / "workstream"):
            with patch("torch.optim.AdamW", side_effect=AssertionError("Training is forbidden")):
                summary = cli.prepare(self.config)
                self.assertEqual(summary["status"], "prepared_only_no_training")
                report = cli.inspect(self.config, 1)
                self.assertEqual(report["status"], "untrained_forward_only")
                self.assertFalse(list(cli.run_dir(self.config).glob("*.pt")))
                manifest = cli.inventory(self.config)
                checkpoint = cli.run_dir(self.config) / "synthetic-untrained.pt"
                torch.save({
                    "model": PolarCompletionNet(**self.config["model"]).state_dict(),
                    "config": self.config, "manifest": manifest,
                }, checkpoint)
                result = cli.evaluate(self.config, "transfer", checkpoint)
                self.assertEqual(result["inner_side"], 16)
                self.assertEqual(result["outer_side"], 32)
                self.assertEqual(result["samples"], len(manifest["splits"]["test"]))
                self.assertEqual(set(result["metrics"]), {"network", "boundary_hold", "fitted_log_distance"})
                with self.assertRaises(FileExistsError):
                    cli.evaluate(self.config, "transfer", checkpoint)


class BaselineMetricTests(unittest.TestCase):
    def test_baselines_recover_constant_and_log_distance_signals(self):
        inputs = torch.zeros(1, 8, 17, 16)
        radii = torch.arange(17)[None, None, :, None]
        mask = (radii < 8).expand(1, 1, 17, 16)
        signal = (0.2 + 0.1 * torch.log1p(radii)).expand_as(mask)
        inputs[:, 1:2] = signal * mask
        inputs[:, 2:3] = mask
        result = baseline_predictions(inputs)
        self.assertTrue(torch.allclose(result["fitted_log_distance"], signal, atol=1e-6))
        self.assertTrue(torch.allclose(result["boundary_hold"][:, :, 8:], signal[:, :, 7:8].expand(1, 1, 9, 16)))

    def test_annulus_metrics_ignore_center_and_use_pixel_counts(self):
        geometry = PolarGeometry(32, 32)
        metrics = CartesianMetrics(geometry, 8)
        mask = ((geometry.cart_radius >= 8) & (geometry.cart_radius < 16)).float()[None]
        target = torch.zeros(1, 1, 32, 32)
        prediction = torch.ones_like(target)
        prediction[~mask.bool()] = 100
        metrics.add("network", prediction, target, mask)
        result = metrics.result()["network"]
        self.assertEqual(result["annulus"]["rmse_normalized"], 1)
        self.assertEqual(result["annulus"]["valid_pixels"], int(mask.sum()))
        self.assertNotIn("rmse_db", result["annulus"])
        self.assertEqual(sum(result[f"distance_quarter_{i}"]["valid_pixels"] for i in range(1, 5)), int(mask.sum()))


class ConvergenceTests(unittest.TestCase):
    def test_stopping_requires_minimum_epochs_and_meaningful_plateau(self):
        convergence = cli.ValidationConvergence(minimum_epochs=5, patience=2, min_delta=0.01)
        self.assertFalse(convergence.update(1, 0.5))
        self.assertFalse(convergence.update(2, 0.4))
        self.assertFalse(convergence.update(3, 0.399))
        self.assertFalse(convergence.update(4, 0.398))
        self.assertTrue(convergence.update(5, 0.397))

    def test_stopping_state_resumes_and_improvements_reset_patience(self):
        convergence = cli.ValidationConvergence(1, 2, 0.01)
        convergence.update(1, 0.5)
        convergence.update(2, 0.499)
        restored = cli.ValidationConvergence(1, 2, 0.01)
        restored.load_state_dict(convergence.state_dict())
        self.assertFalse(restored.update(3, 0.45))
        self.assertEqual(restored.stale_epochs, 0)
        self.assertFalse(restored.update(4, 0.45))
        self.assertTrue(restored.update(5, 0.45))
        with self.assertRaises(FloatingPointError):
            restored.update(6, float("nan"))

    def test_plateau_scheduler_state_resumes_after_learning_rate_reduction(self):
        parameter = torch.nn.Parameter(torch.ones(()))
        optimizer = torch.optim.AdamW([parameter], lr=0.001)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=1, factor=0.5, threshold_mode="abs", threshold=0.001,
        )
        for score in (0.5, 0.5, 0.5):
            scheduler.step(score)
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.0005)
        restored = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer)
        restored.load_state_dict(scheduler.state_dict())
        restored.step(0.5)
        restored.step(0.5)
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.00025)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
