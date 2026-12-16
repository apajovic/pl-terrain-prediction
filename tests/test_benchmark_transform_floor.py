import sys
import unittest
from pathlib import Path

import torch
from torch.utils.data import random_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "python"))

from benchmark_transform_floor import (
    deterministic_validation_indices,
    parse_resolution,
    summarize_errors,
)
from polar_geometry import (
    DifferentiableCartesianToPolar,
    DifferentiablePolarToCartesian,
)


class TransformFloorHelpersTest(unittest.TestCase):
    def test_rectangular_resolution_parsing(self):
        self.assertEqual(parse_resolution([256, 512]), (256, 512))
        self.assertEqual(
            parse_resolution({"radial": 512, "angular": 896}), (512, 896)
        )

    def test_validation_indices_match_training_random_split(self):
        dataset = list(range(20))
        _, validation = random_split(
            dataset,
            [17, 3],
            generator=torch.Generator().manual_seed(42),
        )
        expected = [dataset[index] for index in validation.indices]
        actual = deterministic_validation_indices(20, 42, 0.15)
        self.assertEqual(actual, expected)

    def test_global_metrics_use_pixel_weighting(self):
        summary = summarize_errors(10.0, 4, [1.0, 4.0])
        self.assertEqual(summary["global_masked_mse"], 2.5)
        self.assertAlmostEqual(summary["global_masked_rmse"], 2.5 ** 0.5)
        self.assertEqual(summary["per_image_mse_mean"], 2.5)
        self.assertEqual(summary["valid_pixel_count"], 4)

    def test_rectangular_differentiable_round_trip(self):
        cartesian = torch.rand(2, 1, 32, 32)
        polar = DifferentiableCartesianToPolar((24, 48))(cartesian)
        reconstructed = DifferentiablePolarToCartesian((32, 32))(polar)
        self.assertEqual(polar.shape, (2, 1, 24, 48))
        self.assertEqual(reconstructed.shape, cartesian.shape)


if __name__ == "__main__":
    unittest.main()
