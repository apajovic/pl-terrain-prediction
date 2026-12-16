import importlib.util
from pathlib import Path
import unittest


SPEC = importlib.util.spec_from_file_location(
    "zero_masked",
    Path(__file__).resolve().parents[1] / "src" / "python" / "evaluate_zero_masked_rmse.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ZeroMaskedTests(unittest.TestCase):
    def test_masked_pixels_remain_in_denominator(self):
        result = MODULE.zero_masked_metric({"mse": 4.0, "valid_pixels": 2}, 8, db_scale=1)
        self.assertEqual(result["mse"], 1)
        self.assertEqual(result["rmse_db"], 1)

    def test_no_mask_preserves_metric(self):
        result = MODULE.zero_masked_metric({"mse": 4.0, "valid_pixels": 8}, 8, db_scale=1)
        self.assertEqual(result["rmse_db"], 2)

    def test_invalid_metrics_rejected(self):
        for region in (
            {"mse": 1, "valid_pixels": 9},
            {"mse": -1, "valid_pixels": 2},
            {"mse": float("nan"), "valid_pixels": 2},
            {"mse": 1, "valid_pixels": 0},
        ):
            with self.assertRaises(ValueError):
                MODULE.zero_masked_metric(region, 8)


if __name__ == "__main__":
    unittest.main()
