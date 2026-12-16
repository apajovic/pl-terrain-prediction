import os
import sys
import unittest

import torch


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src", "python"))

from config import get_config
from models.polar_hybrid import PolarTransformerMixer
from run_polar_hybrid_experiments import (
    combination_config,
    completed_requested_budget,
    expand_experiment_runs,
)


class PolarTransformerScalingTest(unittest.TestCase):
    def test_legacy_initialization_is_unchanged(self):
        mixer = PolarTransformerMixer(16, num_layers=2, num_heads=4)
        self.assertTrue(torch.equal(
            mixer.encoder.layers[0].self_attn.in_proj_weight,
            mixer.encoder.layers[1].self_attn.in_proj_weight,
        ))

    def test_independent_initialization_is_deterministic_and_distinct(self):
        torch.manual_seed(42)
        first = PolarTransformerMixer(
            16, num_layers=4, num_heads=4, independent_layer_init=True
        )
        torch.manual_seed(42)
        second = PolarTransformerMixer(
            16, num_layers=4, num_heads=4, independent_layer_init=True
        )
        for left, right in zip(first.parameters(), second.parameters()):
            self.assertTrue(torch.equal(left, right))
        for index in range(1, 4):
            self.assertFalse(torch.equal(
                first.encoder.layers[0].self_attn.in_proj_weight,
                first.encoder.layers[index].self_attn.in_proj_weight,
            ))
            self.assertFalse(torch.equal(
                first.encoder.layers[0].linear1.weight,
                first.encoder.layers[index].linear1.weight,
            ))

    def test_rectangular_forward_backward(self):
        mixer = PolarTransformerMixer(
            16, num_layers=4, num_heads=4, independent_layer_init=True
        )
        inputs = torch.randn(2, 16, 4, 12, requires_grad=True)
        outputs = mixer(inputs)
        self.assertEqual(outputs.shape, inputs.shape)
        outputs.square().mean().backward()
        self.assertTrue(torch.isfinite(inputs.grad).all())

    def test_scaling_matrix_uses_controlled_budget(self):
        config = get_config(
            os.path.join(ROOT, "configs", "polar-transformer-scaling.json")
        )
        runs = expand_experiment_runs(config)
        self.assertEqual(len(runs), 3)
        self.assertEqual(len({run["run_id"] for run in runs}), 3)
        for run in runs:
            run_config = combination_config(config, run)
            self.assertEqual(run_config.get("data.polar_width"), 768)
            self.assertEqual(run_config.get("data.polar_height"), 256)
            self.assertEqual(run_config.get("training.seed"), 42)
            self.assertEqual(run_config.get("training.max_optimizer_steps"), 5000)
            self.assertEqual(run_config.get("training.effective_batch_size"), 32)
            self.assertEqual(run_config.get("training.batch_size"), 2)
            self.assertEqual(run_config.get("training.grad_accum_steps"), 16)
            self.assertTrue(
                run_config.get("model.params.transformer_independent_init")
            )

    def test_completed_run_can_be_extended_without_restarting(self):
        config = get_config(
            os.path.join(ROOT, "configs", "polar-transformer-scaling.json")
        )
        run = expand_experiment_runs(config)[1]
        run_config = combination_config(config, run)
        result = {"status": "complete", "completed_optimizer_steps": 1000}
        self.assertFalse(completed_requested_budget(result, run_config))
        result["completed_optimizer_steps"] = 5000
        self.assertTrue(completed_requested_budget(result, run_config))
        result["status"] = "running"
        self.assertFalse(completed_requested_budget(result, run_config))


if __name__ == "__main__":
    unittest.main()
