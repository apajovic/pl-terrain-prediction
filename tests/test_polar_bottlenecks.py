import os
import sys
import copy
import unittest
from unittest.mock import patch

import torch


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src", "python"))

from models.polar_bottlenecks import (
    PolarAxisAttention,
    PolarLargeKernelBlock,
    build_bottleneck,
)
from models import polar_bottlenecks, polar_hybrid
import run_polar_aspp_ablation as base
import run_polar_bottleneck_ablation as runner


class BottleneckTests(unittest.TestCase):
    def test_replacements_preserve_shape_and_have_finite_gradients(self):
        for kind in ("axial_attention", "large_kernel"):
            with self.subTest(kind=kind):
                context = build_bottleneck(
                    kind, 16, {"depth": 2, "radial_kernel": 3, "angular_kernel": 7}
                )
                x = torch.randn(2, 16, 4, 12, requires_grad=True)
                output = context(x)
                self.assertEqual(output.shape, x.shape)
                output.square().mean().backward()
                self.assertTrue(torch.isfinite(x.grad).all())
                self.assertGreater(x.grad.abs().sum().item(), 0)
                for name, parameter in context.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)

    def test_attention_runs_radius_then_angle(self):
        context = build_bottleneck("axial_attention", 16, {"depth": 1}).eval()
        block = context[0]
        x = torch.randn(2, 16, 4, 12)
        with patch.object(block.radial, "forward", wraps=block.radial.forward) as radial:
            with patch.object(block.angular, "forward", wraps=block.angular.forward) as angular:
                context(x)
        self.assertEqual(radial.call_count, 1)
        self.assertEqual(angular.call_count, 1)
        self.assertEqual(radial.call_args.args[0].shape, x.shape)
        expected = block.radial(radial.call_args.args[0])
        self.assertTrue(torch.allclose(angular.call_args.args[0], expected, atol=1e-6))

    def test_angular_relative_bias_is_circular_but_radius_is_not(self):
        angular = PolarAxisAttention(16, 4, 0, angular=True)
        radial = PolarAxisAttention(16, 4, 0, angular=False)
        with torch.no_grad():
            angular.relative_projection.weight.fill_(1)
            radial.relative_projection.weight.fill_(1)
        angular_bias = angular.relative_bias(12, torch.device("cpu"), torch.float32)
        radial_bias = radial.relative_bias(12, torch.device("cpu"), torch.float32)
        self.assertTrue(torch.allclose(
            angular_bias, torch.roll(angular_bias, (3, 3), (-2, -1)), atol=1e-6
        ))
        self.assertFalse(torch.allclose(
            radial_bias, torch.roll(radial_bias, (3, 3), (-2, -1)), atol=1e-6
        ))

    def test_contexts_are_equivariant_to_angular_roll_in_eval(self):
        for kind in ("axial_attention", "large_kernel"):
            with self.subTest(kind=kind):
                context = build_bottleneck(
                    kind, 16, {"depth": 2, "radial_kernel": 3, "angular_kernel": 7}
                ).eval()
                if kind == "axial_attention":
                    with torch.no_grad():
                        for block in context:
                            block.angular.relative_projection.weight.normal_()
                x = torch.randn(2, 16, 4, 12)
                expected = torch.roll(context(x), 3, -1)
                actual = context(torch.roll(x, 3, -1))
                self.assertTrue(torch.allclose(actual, expected, atol=2e-5, rtol=2e-5))

    def test_large_kernel_wraps_angle_not_radius(self):
        convolution = PolarLargeKernelBlock(1, 3, 5, 1, 0).spatial[1]
        with torch.no_grad():
            convolution.conv.weight.fill_(1)
        angular_impulse = torch.zeros(1, 1, 9, 15)
        angular_impulse[0, 0, 4, 0] = 1
        self.assertGreater(convolution(angular_impulse)[0, 0, 4, -1].item(), 0)
        radial_impulse = torch.zeros_like(angular_impulse)
        radial_impulse[0, 0, 0, 5] = 1
        self.assertEqual(convolution(radial_impulse)[0, 0, -1].abs().sum().item(), 0)

    def test_invalid_architectures_fail_explicitly(self):
        for kind, channels, params in (
            ("unknown", 16, {}),
            ("axial_attention", 0, {}),
            ("axial_attention", 16, {"depth": 0}),
            ("axial_attention", 16, {"heads": 3}),
            ("axial_attention", 16, {"heads": 0}),
            ("large_kernel", 16, {"radial_kernel": 4}),
            ("large_kernel", 16, {"angular_kernel": 0}),
            ("large_kernel", 16, {"mlp_ratio": 0}),
            ("large_kernel", 16, {"dropout": 1}),
            ("axial_mamba", 16, {"mamba_blocks": 0}),
            ("axial_mamba", 16, {"angular_context": -1}),
        ):
            with self.subTest(kind=kind, params=params):
                with self.assertRaises(ValueError):
                    build_bottleneck(kind, channels, params)


class RunnerTests(unittest.TestCase):
    @staticmethod
    def config():
        class Config:
            def get(self, name, default=None):
                if name == "model.params":
                    return {
                        "widths": [8, 16, 16, 16],
                        "depths": [1, 1, 1, 1],
                        "context_routing": "parallel",
                        "multiscale_context": "polar_aspp",
                        "global_mixer": "transformer",
                        "aspp_rate": 4,
                        "transformer_layers": 2,
                        "transformer_heads": 4,
                        "transformer_mlp_ratio": 3,
                        "dropout_rate": 0.05,
                        "transformer_independent_init": True,
                    }
                if name == "bottlenecks":
                    return {
                        "parallel": {},
                        "axial_attention": {"depth": 2, "heads": 4},
                        "large_kernel": {
                            "depth": 2, "radial_kernel": 3, "angular_kernel": 7,
                        },
                        "axial_mamba": {"mamba_blocks": 2},
                    }
                return default

        return Config()

    def test_control_initialization_is_identical_to_previous_screen(self):
        config = self.config()
        reference = polar_hybrid.PolarHybridUNet(config).state_dict()
        expected, _ = base.build_initialized_model(polar_hybrid, config, reference)
        actual, manifest = runner.build_model(
            polar_hybrid, polar_bottlenecks, config, reference, "parallel"
        )
        self.assertEqual(base.state_hash(actual.state_dict()), base.state_hash(expected.state_dict()))
        self.assertEqual(manifest["variant"], "parallel")

    def test_new_contexts_preserve_rng_transfer_and_decoder_gradient_flow(self):
        config = self.config()
        reference = polar_hybrid.PolarHybridUNet(config).state_dict()
        for variant in ("axial_attention", "large_kernel"):
            with self.subTest(variant=variant):
                before_rng = base.checkpoint_integrity(base.capture_rng())
                model, manifest = runner.build_model(
                    polar_hybrid, polar_bottlenecks, config, reference, variant
                )
                self.assertEqual(base.checkpoint_integrity(base.capture_rng()), before_rng)
                base.verify_frozen(model, reference)
                self.assertFalse(any(
                    key.startswith("context.global_mixer.") for key in model.state_dict()
                ))
                output = model(torch.randn(2, 1, 32, 96))
                output.square().mean().backward()
                self.assertGreater(sum(
                    p.grad.abs().sum().item() for p in model.context.parameters()
                    if p.grad is not None
                ), 0)
                optimizer = torch.optim.AdamW(
                    [p for p in model.parameters() if p.requires_grad], lr=1e-5
                )
                optimizer.step()
                base.verify_frozen(model, reference)
                self.assertEqual(
                    manifest["trainable_parameters"],
                    sum(p.numel() for p in model.context.parameters()),
                )
                _, repeated_manifest = runner.build_model(
                    polar_hybrid, polar_bottlenecks, config, reference, variant
                )
                self.assertEqual(manifest, repeated_manifest)

    def test_changed_backbone_or_training_protocol_is_rejected(self):
        from config import get_config

        config = get_config(os.path.join(ROOT, "configs", "polar-bottleneck-ablation.json"))
        value = config.as_dict()
        reference = copy.deepcopy(value)
        reference["model"]["params"].pop("context_routing")
        runner.validate_config(value, reference)
        for key, changed in (
            ("lr", 1e-4), ("max_optimizer_steps", 1000), ("grad_accum_steps", 8),
        ):
            invalid = copy.deepcopy(value)
            invalid["training"][key] = changed
            with self.assertRaises(ValueError):
                runner.validate_config(invalid, reference)
        invalid = copy.deepcopy(value)
        invalid["model"]["params"]["widths"][-1] = 192
        with self.assertRaises(ValueError):
            runner.validate_config(invalid, reference)
        invalid = copy.deepcopy(value)
        invalid["bottlenecks"].pop("axial_mamba")
        with self.assertRaises(ValueError):
            runner.validate_config(invalid, reference)


if __name__ == "__main__":
    unittest.main()
