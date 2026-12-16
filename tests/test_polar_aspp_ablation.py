import os
import sys
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src", "python"))

from models.polar_hybrid import HybridContext, PolarHybridUNet
from models import polar_hybrid
from polar_geometry import DifferentiablePolarToCartesian
import run_polar_aspp_ablation as runner


def context_params(routing="parallel"):
    return {
        "context_routing": routing,
        "multiscale_context": "none" if routing == "transformer_only" else "polar_aspp",
        "global_mixer": "transformer",
        "transformer_layers": 2,
        "transformer_heads": 4,
        "transformer_mlp_ratio": 3,
        "transformer_independent_init": True,
        "dropout_rate": 0.05,
    }


class RecordingShift(nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift
        self.received = None

    def forward(self, x):
        self.received = x
        return x + self.shift


class RoutingTests(unittest.TestCase):
    def test_sequential_receives_only_aspp_output(self):
        context = HybridContext(16, context_params("sequential"))
        context.multiscale = RecordingShift(3)
        context.global_mixer = RecordingShift(7)
        x = torch.randn(2, 16, 4, 12)
        with patch.object(context.project, "forward", side_effect=AssertionError("fusion used")):
            output = context(x)
        self.assertTrue(torch.equal(context.multiscale.received, x))
        self.assertTrue(torch.equal(context.global_mixer.received, x + 3))
        self.assertTrue(torch.equal(output, (x + 3) + 7))

    def test_transformer_only_has_no_aspp_or_fusion_weights(self):
        context = HybridContext(16, context_params("transformer_only"))
        self.assertIsNone(context.multiscale)
        self.assertFalse(any(key.startswith("project.") for key in context.state_dict()))
        context.global_mixer = RecordingShift(7)
        x = torch.randn(2, 16, 4, 12)
        with patch.object(context.project, "forward", side_effect=AssertionError("fusion used")):
            self.assertTrue(torch.equal(context(x), x + 7))
        self.assertIs(context.global_mixer.received, x)

    def test_parallel_paths_remain_independent(self):
        context = HybridContext(16, context_params())
        context.multiscale = RecordingShift(3)
        context.global_mixer = RecordingShift(7)
        context.project = nn.Identity()
        x = torch.randn(2, 16, 4, 12)
        self.assertTrue(torch.equal(context(x), torch.cat((x, x + 3, x + 7), dim=1)))
        self.assertIs(context.global_mixer.received, x)

    def test_old_default_checkpoint_is_strictly_compatible(self):
        params = context_params()
        params.pop("context_routing")
        torch.manual_seed(42)
        legacy = HybridContext(16, params)
        torch.manual_seed(42)
        explicit = HybridContext(16, context_params())
        explicit.load_state_dict(legacy.state_dict(), strict=True)
        legacy.eval()
        explicit.eval()
        x = torch.randn(2, 16, 4, 12)
        self.assertTrue(torch.equal(legacy(x), explicit(x)))
        for routing in ("sequential", "transformer_only"):
            direct = HybridContext(16, context_params(routing))
            self.assertFalse(any(key.startswith("project.") for key in direct.state_dict()))
            with self.assertRaises(RuntimeError):
                direct.load_state_dict(legacy.state_dict(), strict=True)

    def test_all_routes_preserve_requested_context_shape(self):
        x = torch.randn(2, 240, 32, 96)
        for routing in ("parallel", "sequential", "transformer_only"):
            with self.subTest(routing=routing):
                context = HybridContext(240, context_params(routing))
                context.global_mixer = RecordingShift(7)
                if context.multiscale is not None:
                    context.multiscale = RecordingShift(3)
                if routing == "parallel":
                    context.project = nn.Conv2d(720, 240, 1)
                self.assertEqual(context(x).shape, x.shape)

    def test_invalid_combinations_fail(self):
        for params in (
            {**context_params(), "context_routing": "unknown"},
            {**context_params("sequential"), "multiscale_context": "none"},
            {**context_params("sequential"), "global_mixer": "none"},
            {**context_params("transformer_only"), "multiscale_context": "polar_aspp"},
            {**context_params("transformer_only"), "global_mixer": "axial_mamba"},
        ):
            with self.assertRaises(ValueError):
                HybridContext(16, params)

    def test_real_forward_backward_preserves_decoder_skips_and_frozen_weights(self):
        for routing in ("parallel", "sequential", "transformer_only"):
            with self.subTest(routing=routing):
                class Config:
                    def get(self, name, default=None):
                        return {
                            **context_params(routing),
                            "widths": [8, 16, 16, 16],
                            "depths": [1, 1, 1, 1],
                        } if name == "model.params" else default

                model = PolarHybridUNet(Config())
                for name, parameter in model.named_parameters():
                    parameter.requires_grad_(name.startswith("context."))
                frozen = {
                    name: tensor.clone() for name, tensor in model.state_dict().items()
                    if not name.startswith("context.")
                }
                optimizer = torch.optim.AdamW(
                    [p for p in model.parameters() if p.requires_grad], lr=1e-3
                )
                with patch.object(model.decoder[0], "forward", wraps=model.decoder[0].forward) as decode:
                    output = model(torch.randn(2, 1, 32, 96))
                    self.assertEqual(output.shape, (2, 1, 32, 96))
                    self.assertEqual(decode.call_args.args[1].shape[-2:], (8, 24))
                    output.square().mean().backward()
                self.assertGreater(
                    sum(p.grad.abs().sum().item() for p in model.context.parameters()
                        if p.grad is not None), 0
                )
                self.assertTrue(all(p.grad is None for name, p in model.named_parameters()
                                    if not name.startswith("context.")))
                optimizer.step()
                for name, value in frozen.items():
                    self.assertTrue(torch.equal(value, model.state_dict()[name]), name)


class RunnerTests(unittest.TestCase):
    @staticmethod
    def config(routing="parallel"):
        class Config:
            def get(self, name, default=None):
                return {
                    **context_params(routing),
                    "widths": [8, 16, 16, 16],
                    "depths": [1, 1, 1, 1],
                    "aspp_rate": 4,
                } if name == "model.params" else default

        return Config()

    def reference(self):
        return PolarHybridUNet(self.config()).state_dict()

    def test_initialization_matches_by_module_across_routes(self):
        reference = self.reference()
        manifests = []
        for routing in runner.VARIANTS:
            model, manifest = runner.build_initialized_model(
                polar_hybrid, self.config(routing), reference
            )
            runner.verify_frozen(model, reference)
            manifests.append(manifest)
            self.assertFalse(torch.equal(
                model.context.global_mixer.encoder.layers[0].linear1.weight,
                reference["context.global_mixer.encoder.layers.0.linear1.weight"],
            ))
        self.assertEqual(len({m["transformer_sha256"] for m in manifests}), 1)
        self.assertEqual(manifests[0]["aspp_sha256"], manifests[1]["aspp_sha256"])
        self.assertIsNone(manifests[2]["aspp_sha256"])
        self.assertGreater(manifests[0]["trainable_parameters"], manifests[1]["trainable_parameters"])
        self.assertGreater(manifests[1]["trainable_parameters"], manifests[2]["trainable_parameters"])

    def test_transfer_rejects_missing_extra_or_wrong_shape(self):
        reference = self.reference()
        for changed in (
            {k: v for k, v in reference.items() if k != "head.bias"},
            {**reference, "unexpected.weight": torch.zeros(1)},
            {**reference, "head.bias": torch.zeros(2)},
        ):
            with self.assertRaises(ValueError):
                runner.build_initialized_model(polar_hybrid, self.config(), changed)

    def test_order_resumes_across_epoch_boundary_and_rejects_bad_cursor(self):
        order = runner.TrainingOrder(5)
        for _ in range(4):
            order.next_indices(2)
        state = order.state_dict()
        resumed = runner.TrainingOrder(5)
        resumed.load_state_dict(state, expected_consumed=8)
        self.assertEqual(order.next_indices(2), resumed.next_indices(2))
        with self.assertRaises(ValueError):
            resumed.load_state_dict({**state, "cursor": state["cursor"] + 1})
        with self.assertRaises(ValueError):
            resumed.load_state_dict(state, expected_consumed=10)

    def test_invalid_masks_and_nonfinite_output_fail_explicitly(self):
        wrapper = DifferentiablePolarToCartesian((16, 16))
        output = torch.zeros(2, 1, 8, 24)
        target = torch.zeros(2, 1, 16, 16)
        for outdoor in (torch.zeros_like(target), torch.full_like(target, 0.5),
                        torch.full_like(target, float("nan"))):
            with self.assertRaises(ValueError):
                runner.cartesian_errors(output, target, outdoor, wrapper)
        with self.assertRaises(FloatingPointError):
            runner.cartesian_errors(output + float("nan"), target, torch.ones_like(target), wrapper)

    def test_exact_resume_restores_optimizer_rng_and_next_training_batch(self):
        runner.seed_everything(42)
        model, _ = runner.build_initialized_model(polar_hybrid, self.config(), self.reference())
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=1e-5
        )
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        order = runner.TrainingOrder(5)
        generator = torch.Generator().manual_seed(7)
        dataset = [
            (torch.randn(1, 32, 96, generator=generator),
             torch.zeros(1, 32, 96),
             torch.randn(1, 16, 16, generator=generator),
             torch.ones(1, 16, 16)) for _ in range(5)
        ]
        wrapper = DifferentiablePolarToCartesian((16, 16))
        device = torch.device("cpu")
        runner.train_update(model, dataset, order, optimizer, scaler, wrapper, device,
                            accumulation=2)
        history = [{"step": 0, "tuning": {"rmse_db": 2.0}},
                   {"step": 1, "tuning": {"rmse_db": 1.0}}]
        identity = {"variant": "parallel", "protocol_sha256": "test-identity"}
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "last.pt"
            runner.save_resume(checkpoint, model, optimizer, scaler, order, identity, 1,
                               history, copy.deepcopy(model.state_dict()), 1, 1.0, 2.0)
            expected_loss = runner.train_update(
                model, dataset, order, optimizer, scaler, wrapper, device, accumulation=2
            )
            expected_model = copy.deepcopy(model.state_dict())
            expected_optimizer = copy.deepcopy(optimizer.state_dict())
            expected_rng = runner.capture_rng()
            runner.load_resume(checkpoint, model, optimizer, scaler, order, identity, 2,
                               accumulation=2)
            actual_loss = runner.train_update(
                model, dataset, order, optimizer, scaler, wrapper, device, accumulation=2
            )
            self.assertEqual(actual_loss, expected_loss)
            for key, tensor in model.state_dict().items():
                self.assertTrue(torch.equal(tensor, expected_model[key]), key)
            self.assertEqual(runner.checkpoint_integrity(optimizer.state_dict()),
                             runner.checkpoint_integrity(expected_optimizer))
            self.assertEqual(runner.checkpoint_integrity(runner.capture_rng()),
                             runner.checkpoint_integrity(expected_rng))
            with self.assertRaises(ValueError):
                runner.load_resume(checkpoint, model, optimizer, scaler, order,
                                   {**identity, "variant": "sequential"}, 2, accumulation=2)


if __name__ == "__main__":
    unittest.main()
