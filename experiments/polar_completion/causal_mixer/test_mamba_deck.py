"""Mamba deck image, masking and self-contained HTML contracts."""

import unittest

import numpy as np
import torch

from ..geometry import PolarGeometry
from .build_mamba_deck import LABELS, build_html, render_panels


class MambaDeckTests(unittest.TestCase):
    def test_error_panels_only_color_the_beyond_training_annulus(self):
        side = 256
        yy, xx = np.mgrid[:side, :side]
        radius = np.hypot(yy - side // 2, xx - side // 2)
        target = np.full((side, side), 0.5, dtype=np.float32)
        prediction = target + 0.1
        score = (radius >= 64) & (radius < 128)
        panels = render_panels(np.zeros_like(target), np.ones_like(target), target,
                               prediction, score, PolarGeometry(side, 256))
        self.assertEqual(tuple(panels), LABELS)
        absolute = np.asarray(panels["Absolute error"])
        signed = np.asarray(panels["Signed error"])
        background = np.array([233, 238, 243], dtype=np.uint8)
        self.assertTrue(np.array_equal(absolute[128, 180], background))
        self.assertTrue(np.array_equal(signed[128, 180], background))
        self.assertGreater(int(signed[128, 228, 0]), int(signed[128, 228, 2]))
        self.assertTrue(np.array_equal(absolute[128, 128], background))

    def test_deck_has_only_mamba_content_and_five_test_scenes(self):
        panels = {label: {"uri": "data:image/png;base64,dGVzdA=="} for label in LABELS}
        examples = [{"name": f"{i}_1.png", "requested_percentile": p,
                     "rmse_db": 3.0 + i, "panels": panels}
                    for i, p in enumerate((10, 30, 50, 70, 90), 1)]
        metrics = {name: 1.0 for name in (
            "pilot_validation_rmse_db", "pilot_validation_bias_db", "pilot_inner_validation_rmse_db",
            "tenk_validation_rmse_db", "tenk_validation_bias_db", "tenk_inner_validation_rmse_db",
            "final_validation_rmse_db", "final_validation_bias_db", "final_inner_validation_rmse_db",
            "test_rmse_db", "test_mae_db", "test_bias_db")}
        html = build_html(examples, metrics, "abc123", "def456")
        self.assertEqual(html.count('<section class="slide'), 3)
        self.assertEqual(html.count("data:image/png;base64,"), 25)
        self.assertIn("Causal Mamba", html)
        self.assertNotIn("attention", html.lower())
        self.assertNotIn("transformer", html.lower())
        self.assertNotIn("GRU", html)


if __name__ == "__main__":
    unittest.main()
