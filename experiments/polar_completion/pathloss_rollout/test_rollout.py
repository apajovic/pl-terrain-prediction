"""Leakage, geometry, continuation, gradient and matched-model contracts."""

import tempfile
from pathlib import Path
import unittest

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from ..data import CompletionDataset
from ..test_experiment import small_config
from .data import RolloutDataset
from .model import PolarBandNet
from .runner import loss_for, paired_bootstrap
from .diagnose_failure import instrumented_rollout, stratified_names, Statistics


class RolloutTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.config = small_config(self.root)
        self.source = RolloutDataset(["0_1.png"], self.config["data"], 32)

    def tearDown(self):
        self.temporary.cleanup()

    def test_existing_targets_and_annulus_masks_are_identical(self):
        self.source.config = {**self.source.config, "conditioning": "terrain_only"}
        sample = self.source[0]
        old = CompletionDataset(["0_1.png"], self.config["data"], 16, 32)[0]
        self.assertTrue(torch.equal(sample["cart_target"], old["cart_target"]))
        self.assertTrue(torch.equal(sample["polar_target"], old["polar_target"]))
        radius = self.source.geometry.cart_radius
        self.assertTrue(torch.equal(sample["cart_mask"] * (radius >= 8), old["cart_mask"]))
        self.assertEqual(float(sample["inner_mask"].sum()), 0)
        self.assertEqual(float(sample["inputs"][1, -1].sum()), 0)

    def test_no_target_value_changes_model_inputs(self):
        before = self.source[0]
        path = Path(self.config["data"]["target_dir"]) / "0_1.png"
        Image.fromarray(np.full((32, 32), 255, dtype=np.uint8)).save(path)
        after = self.source[0]
        self.assertTrue(torch.equal(before["inputs"], after["inputs"]))
        self.assertFalse(torch.equal(before["cart_target"], after["cart_target"]))

    def test_interrupted_rollout_equals_continuous_and_feedback_has_gradients(self):
        inputs = self.source[0]["inputs"][None]
        model = PolarBandNet(True, width=8).eval()
        full = model(inputs)
        first, state = model.rollout(inputs, stop_row=8)
        state.hidden.retain_grad()
        state.feedback.retain_grad()
        second, _ = model.rollout(inputs, state)
        self.assertTrue(torch.equal(torch.cat((first, second), 2), full[:, :, :-1]))
        second.square().mean().backward()
        self.assertGreater(float(state.hidden.grad.abs().sum()), 0)
        self.assertGreater(float(state.feedback.grad.abs().sum()), 0)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))

    def test_models_are_parameter_matched_and_circular_at_both_sizes(self):
        control, rollout = PolarBandNet(False, width=8), PolarBandNet(True, width=8)
        self.assertEqual(sum(p.numel() for p in control.parameters()), sum(p.numel() for p in rollout.parameters()))
        for side in (16, 32):
            inputs = next(iter(DataLoader(RolloutDataset(["0_1.png"], self.config["data"], side))))["inputs"]
            for model in (control, rollout):
                original = model(inputs)
                shifted = model(inputs.roll(4, -1))
                self.assertEqual(original.shape[-2:], (side // 2 + 1, 32))
                self.assertTrue(torch.allclose(original.roll(4, -1), shifted, atol=2e-6))
                original.square().mean().backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
                model.zero_grad(set_to_none=True)

    def test_existing_objective_works_over_whole_rollout_and_core_seams(self):
        batch = next(iter(DataLoader(self.source)))
        model = PolarBandNet(True, width=8)
        prediction = model(batch["inputs"])
        loss, cart = loss_for(prediction, batch, self.source.geometry, self.config["loss"])
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.equal(cart, self.source.geometry.to_cartesian(prediction.float())))
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))

    def test_paired_bootstrap_checks_masks_and_preserves_improvement_direction(self):
        control = {"terrain_group_sse_count": {"beyond_extent": {"a": [4.0, 100], "b": [9.0, 200]}}}
        candidate = {"terrain_group_sse_count": {"beyond_extent": {"a": [1.0, 100], "b": [2.0, 200]}}}
        result = paired_bootstrap(control, candidate)
        self.assertLess(result["candidate_minus_control_rmse_db_ci95"][1], 0)
        candidate["terrain_group_sse_count"]["beyond_extent"]["a"][1] = 90
        with self.assertRaisesRegex(ValueError, "masks differ"):
            paired_bootstrap(control, candidate)

    def test_native_instrumentation_matches_frozen_rollout(self):
        inputs = self.source[0]["inputs"][None]
        model = PolarBandNet(True, width=8).eval()
        with torch.no_grad():
            instrumented, trace = instrumented_rollout(model, inputs)
            self.assertTrue(torch.equal(instrumented, model(inputs)))
        self.assertEqual(len(trace), 2)

    def test_diagnostic_sampling_uses_distinct_transmitters_and_prefers_originals(self):
        names = ["1_1_flipped.png", "1_1.png", "1_2.png", "2_1_rot090.png", "2_1.png"]
        selected = stratified_names(names)
        self.assertEqual(set(selected), {"1_1.png", "1_2.png", "2_1.png"})
        self.assertEqual(selected, stratified_names(list(reversed(names))))

    def test_diagnostic_bias_decomposition_is_masked(self):
        stats = Statistics()
        stats.add("example", torch.tensor([1.0, 0.0, float("nan")]),
                  torch.tensor([0.0, 0.0, 0.0]), torch.tensor([1, 1, 0]))
        result = stats.result()["example"]
        self.assertEqual(result["pixels"], 2)
        self.assertAlmostEqual(result["mean_gain_error_db"], 43.5)
        self.assertAlmostEqual(result["rmse_db"] ** 2,
                               result["mean_gain_error_db"] ** 2 + result["bias_removed_rmse_db_oracle_diagnostic"] ** 2)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
