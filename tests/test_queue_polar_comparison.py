import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "python"))

from config import Config
import queue_polar_comparison as queue
from run_polar_radiomamba_comparison import config_signature, run_config
from run_polar_hybrid_experiments import write_json


class PolarComparisonQueueTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.predecessor = Config(
            data={"input_dir": "same-data"},
            training={"seed": 42},
            comparison={
                "output_dir": str(self.root / "prior"),
                "max_optimizer_steps": 100000,
                "runs": [
                    {"id": "first", "model": {"name": "old"}},
                    {"id": "second", "model": {"name": "old"}},
                ],
            },
        )
        self.config = copy.deepcopy(self.predecessor)
        self.config.set("comparison.output_dir", str(self.root / "new"))
        self.config.set("comparison.runs", [
            {"id": "scaled", "model": {"name": "new"}}
        ])

    def result(self, index, status="complete", split="same-split"):
        specification = self.predecessor.get("comparison.runs")[index]
        path = (
            self.root / "prior" / specification["id"] / "result.json"
        )
        write_json(str(path), {
            "status": status,
            "config_signature": config_signature(
                run_config(self.predecessor, specification)
            ),
            "validation_split_sha256": split,
        })

    def test_dependency_states_and_mismatches(self):
        self.assertEqual(
            queue.dependency_state(self.predecessor)["waiting"], ["first", "second"]
        )
        self.result(0)
        self.result(1, "running")
        state = queue.dependency_state(self.predecessor)
        self.assertEqual(state["completed"], ["first"])
        self.assertEqual(state["waiting"], ["second"])
        self.result(1)
        self.assertFalse(queue.dependency_state(self.predecessor)["waiting"])
        self.result(1, split="different")
        with self.assertRaisesRegex(ValueError, "different validation"):
            queue.dependency_state(self.predecessor)
        self.result(1, status="failed")
        with self.assertRaisesRegex(ValueError, "unexpected predecessor status"):
            queue.dependency_state(self.predecessor)
        self.result(1)
        self.predecessor.set("training.seed", 99)
        with self.assertRaisesRegex(ValueError, "configuration mismatch"):
            queue.dependency_state(self.predecessor)

    def test_waits_for_process_exit_even_after_results_complete(self):
        self.result(0)
        self.result(1)
        with patch.object(queue.os, "pidfd_open", return_value=123), patch.object(
            queue.os, "close"
        ) as close, patch.object(queue.select, "poll") as poll, patch.object(
            queue.time, "sleep"
        ) as sleep, patch.object(queue, "run_comparison", return_value=[]) as run:
            poll.return_value.poll.side_effect = [[], [(123, 1)]]
            queue.run_queue(self.config, self.predecessor, 476)
        sleep.assert_called_once_with(300)
        close.assert_called_once_with(123)
        run.assert_called_once_with(
            self.config, expected_validation_hash="same-split"
        )
        state = json.loads((self.root / "new" / "queue.json").read_text())
        self.assertEqual(state["status"], "complete")

    def test_exited_incomplete_predecessor_blocks_gpu_work(self):
        self.result(0)
        with patch.object(
            queue.os, "pidfd_open", side_effect=ProcessLookupError
        ), patch.object(queue, "run_comparison") as run:
            with self.assertRaisesRegex(RuntimeError, "exited before completing"):
                queue.run_queue(self.config, self.predecessor, 476)
        run.assert_not_called()
        state = json.loads((self.root / "new" / "queue.json").read_text())
        self.assertEqual(state["status"], "failed")
        self.assertIn("second", state["error"])

    def test_completed_predecessor_can_resume_queue_after_exit(self):
        self.result(0)
        self.result(1)
        with patch.object(
            queue.os, "pidfd_open", side_effect=ProcessLookupError
        ), patch.object(queue, "run_comparison", return_value=[]) as run:
            queue.run_queue(self.config, self.predecessor, 476)
        run.assert_called_once_with(
            self.config, expected_validation_hash="same-split"
        )

    def test_training_failure_is_recorded_and_raised(self):
        self.result(0)
        self.result(1)
        with patch.object(
            queue.os, "pidfd_open", side_effect=ProcessLookupError
        ), patch.object(queue, "run_comparison", side_effect=RuntimeError("CUDA OOM")):
            with self.assertRaisesRegex(RuntimeError, "CUDA OOM"):
                queue.run_queue(self.config, self.predecessor, 476)
        state = json.loads((self.root / "new" / "queue.json").read_text())
        self.assertEqual(state["status"], "failed")
        self.assertEqual(state["error"], "CUDA OOM")

    def test_rejects_protocol_changes_and_shared_outputs(self):
        for section in ("data", "training"):
            changed = copy.deepcopy(self.config)
            changed.set(section, {"different": True})
            with self.assertRaisesRegex(ValueError, "protocols differ"):
                queue.run_queue(changed, self.predecessor, 476)
        changed = copy.deepcopy(self.config)
        changed.set("comparison.max_optimizer_steps", 1000)
        with self.assertRaisesRegex(ValueError, "stopping protocols differ"):
            queue.run_queue(changed, self.predecessor, 476)
        with self.assertRaisesRegex(ValueError, "separate output directory"):
            queue.run_queue(self.predecessor, self.predecessor, 476)
        with self.assertRaisesRegex(ValueError, "Polling interval"):
            queue.run_queue(self.config, self.predecessor, 476, poll_seconds=0)
        with self.assertRaisesRegex(ValueError, "PID"):
            queue.run_queue(self.config, self.predecessor, -1)


if __name__ == "__main__":
    unittest.main()
