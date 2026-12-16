import importlib.util
from pathlib import Path
import unittest


SPEC = importlib.util.spec_from_file_location(
    "polar_improvement",
    Path(__file__).resolve().parents[1] / "src" / "python" / "run_polar_improvement.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ImprovementTests(unittest.TestCase):
    def test_map_groups_stay_together(self):
        names = [f"{i}_1_unwrap.png" for i in range(40)]
        names += [f"{i}_2_flipped_unwrap.png" for i in range(40)]
        tuning, holdout = MODULE.split_positions(names)
        self.assertEqual(MODULE.split_positions(names), (tuning, holdout))
        self.assertEqual(set(tuning) | set(holdout), set(range(80)))
        self.assertFalse(set(tuning) & set(holdout))
        for i in range(40):
            self.assertEqual(i in tuning, i + 40 in tuning)

    def test_complementary_errors_cancel(self):
        moments = [4.0, 4.0, -4.0, 4]
        self.assertEqual(MODULE.optimal_blend(moments), 0.5)
        self.assertEqual(MODULE.blend_mse(moments, 0.5), 0)

    def test_blend_endpoints_and_clamping(self):
        moments = [1.0, 4.0, 2.0, 2]
        self.assertEqual(MODULE.optimal_blend(moments), 0)
        self.assertEqual(MODULE.blend_mse(moments, 0), 0.5)
        self.assertEqual(MODULE.blend_mse(moments, 1), 2)

    def test_empty_partition_rejected(self):
        with self.assertRaises(ValueError):
            MODULE.optimal_blend([0, 0, 0, 0])

    def test_plateau_reduces_lr_and_improvement_resets_counters(self):
        state = MODULE.plateau_update(2, 1, 3, 3, 1e-5, 4, 2e-6)
        self.assertEqual(state, (1, 4, 0, 5e-6))
        state = MODULE.plateau_update(0.9, *state[:3], state[3], 4, 2e-6)
        self.assertEqual(state, (0.9, 0, 0, 5e-6))

    def test_plateau_floor_and_nonfinite_rejection(self):
        state = MODULE.plateau_update(2, 1, 1, 3, 2e-6, 4, 2e-6)
        self.assertEqual(state[3], 2e-6)
        with self.assertRaises(ValueError):
            MODULE.plateau_update(float("nan"), 1, 0, 0, 1e-5, 4, 2e-6)

    def test_continuation_can_select_subset_but_not_change_data_or_loss(self):
        previous = {
            "reference_split_sha256": "split", "checkpoint_sha256": "weights",
            "source_sha256": {"train.py": "source"},
            "tuning_filenames": ["a"], "holdout_filenames": ["b"],
            "learning_rate": 1e-5,
            "trials": {"a": {"polar_weight": 0}, "b": {"polar_weight": 1}},
        }
        current = {**previous, "trials": {"a": {"polar_weight": 0}}}
        MODULE.validate_predecessor(previous, current)
        for changed in (
            {**current, "holdout_filenames": ["c"]},
            {**current, "trials": {"a": {"polar_weight": 1}}},
            {**current, "source_sha256": {"train.py": "changed"}},
        ):
            with self.assertRaises(ValueError):
                MODULE.validate_predecessor(previous, changed)


if __name__ == "__main__":
    unittest.main()
