"""Contracts for the isolated cumulative extrapolation ablations."""

import copy
import json
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader

from .geometry import PolarGeometry
from .model import ChannelLayerNorm, CircularRadialConvGRU, PolarCompletionNet, distance_anchor_baseline
from .objective import completion_loss
from . import test_experiment as fixtures
from . import cli
from .run_improvements import configurations


def anchor_inputs(angles=32):
    geometry = PolarGeometry(32, angles)
    inputs = torch.zeros(1, 8, 17, angles)
    inputs[:, 2:3, :8] = 1
    radius = geometry.radii[None, None, :, None].clamp_min(1)
    signal = (0.8 - 20 / 87 * radius.log10()).expand(1, 1, 17, angles)
    inputs[:, 1:2] = signal * inputs[:, 2:3]
    inputs[:, 3:7] = geometry.coordinates(8, 1, 128)
    inputs[:, 7:8] = 1
    return inputs, signal


class AnchorTests(unittest.TestCase):
    def test_distance_trend_ignores_buildings_unknown_gain_and_missing_rays(self):
        inputs, expected = anchor_inputs()
        inputs[:, 0:1, :8, :5] = 1
        inputs[:, 1:2, :8, :5] = 0
        inputs[:, 1:2, 8:] = 1000
        actual = distance_anchor_baseline(inputs)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))
        self.assertAlmostEqual(float(actual[0, 0, 8, 10] - actual[0, 0, 16, 10]),
                               20 / 87 * torch.tensor(2.0).log10().item(), places=6)

    def test_no_outdoor_anchor_is_an_explicit_error(self):
        inputs, _ = anchor_inputs()
        inputs[:, :1] = 1
        with self.assertRaisesRegex(ValueError, "outdoor known sample"):
            distance_anchor_baseline(inputs)

    def test_amplitude_equivariance_with_a_nonzero_learned_residual(self):
        inputs, _ = anchor_inputs()
        inputs[:, :1, :8, :5] = 1
        inputs[:, 1:2, :8, :5] = 0
        changed = inputs.clone()
        changed[:, 1:2] += 0.05 * changed[:, 2:3] * (changed[:, :1] <= 0)
        for relative in (False, True):
            model = PolarCompletionNet(base_channels=4, residual_prediction=True,
                                       normalization="channel", relative_coordinates=relative).eval()
            nn.init.normal_(model.head.weight, std=0.01)
            with torch.no_grad():
                original, shifted = model(inputs), model(changed)
            unknown = inputs[:, 2:3] == 0
            self.assertTrue(torch.allclose((shifted - original)[unknown],
                                          torch.full_like(original[unknown], 0.05), atol=2e-6))
            self.assertTrue(torch.equal(original[inputs[:, 2:3].bool()], inputs[:, 1:2][inputs[:, 2:3].bool()]))


class ArchitectureTests(unittest.TestCase):
    def test_suite_is_cumulative_and_preserves_approved_training_and_geometry(self):
        base = json.loads(cli.DEFAULT_CONFIG.read_text(encoding="utf-8"))
        original = copy.deepcopy(base)
        configs = configurations(base)
        self.assertEqual(len(configs), 5)
        self.assertEqual(base, original)
        for index, config in enumerate(configs):
            self.assertEqual(config["task"], base["task"])
            self.assertEqual(config["training"], base["training"])
            self.assertEqual(config["split"], base["split"])
            self.assertEqual(config["model"]["base_channels"], 32)
            self.assertTrue(config["model"]["residual_prediction"])
            self.assertEqual(config["model"].get("normalization", "group"), "channel" if index >= 1 else "group")
            self.assertEqual(config["model"].get("relative_coordinates", False), index >= 2)
            self.assertEqual(config["model"].get("angular_recurrence", False), index >= 3)
            if index < 4:
                self.assertEqual(config["loss"], base["loss"])
        self.assertEqual(configs[-1]["loss"]["polar_weight"], 0.1)
        self.assertEqual(configs[-1]["loss"]["cartesian_weight"], 1)
        self.assertEqual(len({config["run_name"] for config in configs}), 5)

    def test_channel_norm_does_not_depend_on_other_spatial_positions(self):
        norm = ChannelLayerNorm(8)
        original = torch.randn(2, 8, 5, 16)
        extended = torch.cat((original, torch.randn_like(original) * 100), dim=2)
        self.assertTrue(torch.equal(norm(original), norm(extended)[:, :, :5]))

    def test_convgru_is_circular_and_parameter_matched(self):
        model = PolarCompletionNet(angular_recurrence=True, normalization="channel")
        baseline = PolarCompletionNet()
        self.assertLess(abs(sum(p.numel() for p in model.parameters()) /
                            sum(p.numel() for p in baseline.parameters()) - 1), 0.01)
        block = CircularRadialConvGRU(8).eval()
        original = torch.randn(1, 8, 5, 16)
        with torch.no_grad():
            self.assertTrue(torch.allclose(block(original.roll(3, -1)),
                                           block(original).roll(3, -1), atol=2e-6))
        self.assertFalse(any(isinstance(m, nn.GroupNorm) for m in model.modules()))


class ImprovementDatasetTests(unittest.TestCase):
    setUp = fixtures.DatasetTests.setUp
    tearDown = fixtures.DatasetTests.tearDown
    source = fixtures.DatasetTests.source
    def test_all_cumulative_models_have_finite_backward_at_both_sizes(self):
        settings = {"base_channels": 4, "residual_prediction": True}
        for addition in ({}, {"normalization": "channel"}, {"relative_coordinates": True},
                         {"angular_recurrence": True}):
            settings.update(addition)
            model = PolarCompletionNet(**settings)
            for inner, outer in ((8, 16), (16, 32)):
                batch = next(iter(DataLoader(self.source(inner=inner, outer=outer), batch_size=1)))
                model.zero_grad(set_to_none=True)
                prediction = model(batch["inputs"])
                loss, _ = completion_loss(prediction, batch, self.source(inner=inner, outer=outer).geometry,
                                          {**self.config["loss"], "polar_weight": 0.1,
                                           "cartesian_weight": 1.0, "gradient_weight": 0.01})
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in model.parameters()))
                self.assertGreater(float(model.head.weight.grad.abs().sum()), 0)

    def test_mse_only_loss_ignores_polar_target_when_auxiliaries_are_disabled(self):
        source = self.source()
        batch = next(iter(DataLoader(source, batch_size=1)))
        prediction = PolarCompletionNet(base_channels=4)(batch["inputs"])
        settings = {"huber_beta": 0.02, "polar_weight": 0,
                    "cartesian_weight": 1, "gradient_weight": 0}
        before, _ = completion_loss(prediction, batch, source.geometry, settings)
        changed = copy.deepcopy(batch)
        changed["polar_target"] += 100
        after, _ = completion_loss(prediction, changed, source.geometry, settings)
        self.assertTrue(torch.equal(before, after))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
