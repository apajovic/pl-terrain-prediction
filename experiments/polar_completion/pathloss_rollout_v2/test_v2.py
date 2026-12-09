"""Controlled halo/feedback ablations and known-center leakage contracts."""

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from ..test_experiment import small_config
from ..pathloss_rollout.data import RolloutDataset
from .data import LocalDataset, verify_prediction_provenance
from .model import LocalBandNet
from .engine import loss_for, training_prediction


class V2Tests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.config = small_config(self.root)

    def tearDown(self):
        self.temporary.cleanup()

    def sample(self, known_side=0):
        return LocalDataset(["0_1.png"], self.config["data"], 32, known_side)[0]

    def test_exact_target_and_mask_parity(self):
        expected = RolloutDataset(["0_1.png"], self.config["data"], 32)[0]
        sample = self.sample()
        for key in ("inputs", "cart_target", "cart_mask", "polar_target", "polar_mask"):
            self.assertTrue(torch.equal(sample[key], expected[key]), key)

    def test_halo_covers_actual_receptive_field(self):
        torch.manual_seed(42)
        a = LocalBandNet(True, width=8, context_halo=12).eval()
        b = LocalBandNet(True, width=8, context_halo=16).eval()
        b.load_state_dict(a.state_dict(), strict=True)
        inputs = torch.randn(1, 5, 65, 32)
        inputs[:, 1:2] = 1
        with torch.no_grad():
            self.assertTrue(torch.allclose(a(inputs), b(inputs), atol=2e-6))
        with self.assertRaisesRegex(ValueError, "receptive field"):
            LocalBandNet(True, context_halo=8)

    def test_feedback_is_the_only_difference_between_parameter_matched_arms(self):
        a, b = LocalBandNet(False, width=8), LocalBandNet(True, width=8)
        b.load_state_dict(a.state_dict(), strict=True)
        self.assertEqual(sum(p.numel() for p in a.parameters()), sum(p.numel() for p in b.parameters()))
        inputs = self.sample()["inputs"][None]
        first_a, state_a = a.rollout(inputs, stop_row=8)
        first_b, state_b = b.rollout(inputs, stop_row=8)
        self.assertTrue(torch.equal(first_a, first_b))
        state_a.feedback += 100
        base_state = a.initial_state(inputs)
        base_state.hidden, base_state.next_row = state_a.hidden, 8
        remaining, _ = a.rollout(inputs, state_a)
        unchanged, _ = a.rollout(inputs, base_state)
        self.assertTrue(torch.equal(remaining, unchanged))
        self.assertFalse(torch.equal(a(inputs), b(inputs)))

    def test_continuation_gradients_and_circular_upsampling(self):
        inputs = self.sample()["inputs"][None]
        for feedback in (False, True):
            model = LocalBandNet(feedback, width=8)
            full = model(inputs)
            first, state = model.rollout(inputs, stop_row=8)
            state.hidden.retain_grad()
            state.feedback.retain_grad()
            second, _ = model.rollout(inputs, state)
            self.assertTrue(torch.equal(torch.cat((first, second), 2), full[:, :, :-1]))
            self.assertTrue(torch.allclose(model(inputs.roll(4, -1)), full.roll(4, -1), atol=2e-6))
            second.square().mean().backward()
            self.assertGreater(state.hidden.grad.abs().sum().item(), 0)
            if feedback:
                self.assertGreater(state.feedback.grad.abs().sum().item(), 0)
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_shorter_supervision_actually_stops_recurrence(self):
        batch = next(iter(DataLoader(LocalDataset(["0_1.png"], self.config["data"], 32), batch_size=1)))
        geometry = LocalDataset(["0_1.png"], self.config["data"], 32).geometry
        model = LocalBandNet(True, width=8)
        steps = []
        hook = model.gru.register_forward_hook(lambda *args: steps.append(1))
        prediction = training_prediction(model, batch, geometry, 8)
        hook.remove()
        self.assertEqual(len(steps), 1)
        self.assertEqual(prediction.shape[-2], geometry.radius + 1)
        self.assertFalse(batch["cart_mask"][geometry.cart_radius[None] >= 8].any())
        loss, _ = loss_for(prediction, batch, geometry, self.config["loss"])
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

    def test_known_mask_excludes_source_padding_for_off_center_transmitter(self):
        antenna_path = Path(self.config["data"]["transmitter_dir"]) / "0_1.png"
        antenna = np.zeros((32, 32), dtype=np.uint8)
        antenna[2, 2] = 255
        Image.fromarray(antenna).save(antenna_path)
        sample = self.sample(16)
        self.assertEqual(sample["inner_mask"][0, 15, 15].item(), 1)
        self.assertEqual(sample["inner_mask"][0, 12, 12].item(), 0)
        self.assertEqual(sample["inner_cart"][0, 12, 12].item(), 0)

    def test_conditioned_source_is_masked_before_interpolation_and_copied_exactly(self):
        before = self.sample(16)
        target = Path(self.config["data"]["target_dir"]) / "0_1.png"
        array = np.array(Image.open(target), copy=True)
        yy, xx = np.mgrid[:32, :32]
        array[(yy - 16) ** 2 + (xx - 16) ** 2 >= 8 ** 2] = 240
        Image.fromarray(array).save(target)
        after = self.sample(16)
        self.assertTrue(torch.equal(before["inputs"], after["inputs"]))
        self.assertFalse(torch.equal(before["cart_target"], after["cart_target"]))
        model = LocalBandNet(True, width=8, conditioned=True)
        predicted = model(before["inputs"][None])
        known = before["inputs"][None, 6:7].bool()
        self.assertTrue(torch.equal(predicted[known], before["inputs"][None, 5:6][known]))

    def test_prediction_provenance_rejects_leaking_terrain_groups(self):
        manifest = {"pair_sha256": "dataset", "splits": {"train": ["0_1.png"], "validation": ["1_1.png"], "test": ["2_1.png"]}}
        report = {"status": "complete", "pair_sha256": "dataset", "known_side": 16,
                  "canonical_side": 32, "source_context_side": 16, "target_encoding": "PNG/255",
                  "trained_terrain_groups": ["0"], "prediction_sha256": {name: "hash" for names in manifest["splits"].values() for name in names}}
        path = self.root / "provenance.json"
        path.write_text(json.dumps(report))
        verify_prediction_provenance(path, manifest, 16, 32)
        report["trained_terrain_groups"].append("2")
        path.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "training groups"):
            verify_prediction_provenance(path, manifest, 16, 32)

    def test_predicted_center_is_not_oracle_and_cache_tampering_is_rejected(self):
        directory = self.root / "predictions"
        directory.mkdir()
        path = directory / "0_1.npy"
        np.save(path, np.full((16, 16), 0.7, dtype=np.float32))
        provenance = {"prediction_sha256": {"0_1.png": hashlib.sha256(path.read_bytes()).hexdigest()}}
        (directory / "provenance.json").write_text(json.dumps(provenance))
        source = LocalDataset(["0_1.png"], self.config["data"], 32, 16, str(directory))
        sample = source[0]
        known = sample["inputs"][6].bool()
        self.assertTrue(torch.allclose(sample["inputs"][5][known], torch.full_like(sample["inputs"][5][known], 0.7)))
        np.save(path, np.zeros((16, 16), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            source[0]


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
