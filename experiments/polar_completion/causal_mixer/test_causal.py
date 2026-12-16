"""Causality, angular periodicity and objective contracts for matched mixers."""

import unittest

import torch

from .model import CausalAttention, CausalBandNet


class CausalTests(unittest.TestCase):
    def setUp(self):
        self.rng_state = torch.get_rng_state()

    def tearDown(self):
        torch.set_rng_state(self.rng_state)

    def test_attention_rejects_future_information_and_uses_fixed_offsets(self):
        torch.manual_seed(1)
        mixer = CausalAttention(16, 4).eval()
        inputs = torch.randn(3, 10, 16)
        changed = inputs.clone()
        changed[:, 5:] += 20
        self.assertTrue(torch.allclose(mixer(inputs)[:, :5], mixer(changed)[:, :5], atol=1e-6))
        self.assertTrue(torch.allclose(mixer(inputs)[:, :5], mixer(inputs[:, :5]), atol=1e-6))

    def test_band_prefix_and_circular_angular_shift(self):
        torch.manual_seed(2)
        model = CausalBandNet("attention", width=8).eval()
        inputs = torch.randn(1, 5, 33, 32)
        inputs[:, 1] = 1
        full = model(inputs)
        prefix = model(inputs, stop_row=16)
        self.assertTrue(torch.allclose(prefix[:, :, :-1], full[:, :, :16], atol=3e-6))
        self.assertTrue(torch.allclose(model(inputs.roll(4, -1)), full.roll(4, -1), atol=3e-6))
        full.square().mean().backward()
        self.assertTrue(all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                            for parameter in model.parameters()))

    def test_prefix_does_not_depend_on_later_summaries(self):
        model = CausalBandNet("attention", width=8).eval()
        summaries = torch.randn(1, 8, 16, 16)
        changed = summaries.clone()
        changed[:, 4:] += 100
        self.assertTrue(torch.allclose(model.mix(summaries)[:, :4], model.mix(changed)[:, :4], atol=2e-6))

    def test_invalid_mixer_and_stop_fail_explicitly(self):
        with self.assertRaisesRegex(ValueError, "Mixer"):
            CausalBandNet("other", width=8)
        model = CausalBandNet("attention", width=8)
        with self.assertRaisesRegex(ValueError, "aligned"):
            model(torch.randn(1, 5, 33, 32), stop_row=9)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
