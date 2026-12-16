import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "python"))

import continue_polar_axial_finetune as continuation
import run_polar_aspp_ablation as base
import run_polar_axial_finetune as runner
import run_polar_bottleneck_ablation as bn


def settings():
    config = json.loads((ROOT / "configs" / "polar-axial-finetune.json").read_text())
    args = runner.parse_args([
        "--stage", "p3-full", "--parent", "p3check-ctx1e-4:last", "--trainable", "all",
        "--lr-context", "1e-4", "--lr-decoder", "3e-5", "--lr-encoder", "2e-6",
        "--schedule", "plateau", "--steps", "10000", "--interval", "250"])
    return runner.stage_settings(args, config)


def result(stage_settings, reason="budget", scale=1.0):
    return {"settings": stage_settings, "stop_reason": reason, "schedule": {"scale": scale},
            "tuning": {"rmse_db": 2.0}}


class ContinuationTests(unittest.TestCase):
    def test_resume_command_preserves_stage_settings(self):
        expected = settings()
        command = continuation.stage_command(Path("output"), "p3-full", expected)
        args = runner.parse_args(command[2:])
        config = json.loads((ROOT / "configs" / "polar-axial-finetune.json").read_text())
        self.assertEqual(runner.stage_settings(args, config), expected)
        self.assertEqual(args.stage, "p3-full")

    def test_continuation_keeps_reduced_rates_and_selected_parent(self):
        next_stage = continuation.next_settings(result(settings(), "early_stop", 0.25), "p3-full")
        self.assertEqual(next_stage["parent"], "p3-full:best")
        self.assertEqual(next_stage["steps"], 10000)
        self.assertEqual(next_stage["trainable"], "all")
        self.assertEqual(next_stage["warmup"], 0)
        self.assertAlmostEqual(next_stage["lrs"]["context"], 2.5e-5)
        self.assertAlmostEqual(next_stage["lrs"]["decoder_head"], 7.5e-6)
        self.assertAlmostEqual(next_stage["lrs"]["encoder"], 5e-7)
        command = continuation.stage_command(Path("output"), "p4-cont-0001", next_stage)
        config = json.loads((ROOT / "configs" / "polar-axial-finetune.json").read_text())
        self.assertEqual(runner.stage_settings(runner.parse_args(command[2:]), config), next_stage)

    def test_convergence_requires_plateau_after_starting_at_floor(self):
        first = result(settings(), "early_stop", 0.01)
        self.assertFalse(continuation.converged(first))
        floor_settings = continuation.next_settings(first, "p3-full")
        self.assertAlmostEqual(max(floor_settings["lrs"].values()), floor_settings["min_lr"])
        self.assertFalse(continuation.converged(result(floor_settings, "budget")))
        self.assertTrue(continuation.converged(result(floor_settings, "early_stop")))

    def test_campaign_continues_across_budgets_until_floor_plateau(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            first = output / "p3-full"
            first.mkdir()
            base.write_json(first / "stage.json", {"identity": {"settings": settings()}})
            stages = []

            def finish_stage(_output, stage, current):
                stages.append(stage)
                reason = "budget" if len(stages) < 3 else "early_stop"
                scale = (0.25 if len(stages) == 1 else
                         current["min_lr"] / max(current["lrs"].values()) if len(stages) == 3
                         else 1.0)
                return {**result(current, reason, scale), "best_global_step": len(stages) * 1000,
                        "best_sha256": "chosen-checkpoint"}

            with patch.object(continuation, "ensure_stage", side_effect=finish_stage), \
                    patch.object(continuation, "evaluate_final",
                                 return_value={"comparison": {"rmse_db": 1.9}}) as evaluate:
                continuation.run_campaign(output)
            self.assertEqual(stages, ["p3-full", "p4-cont-0001", "p4-cont-0002", "p4-cont-0003"])
            evaluate.assert_called_once()
            self.assertEqual(evaluate.call_args.args[1], "p4-cont-0003")
            self.assertEqual(json.loads((output / "continuation-status.json").read_text())["state"],
                             "complete")

    def test_result_checks_seal_identity_and_checkpoint_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            stage_settings = settings()
            identity = {"settings": stage_settings}
            base.write_json(directory / "stage.json", {"identity": identity})
            for name in ("last.pt", "best.pth", "best_full.pt"):
                (directory / name).write_bytes(name.encode())
            value = {**result(stage_settings), "status": "complete", "stage": "p3-full",
                     "identity": identity, "last_sha256": base.file_hash(directory / "last.pt"),
                     "best_sha256": base.file_hash(directory / "best.pth"),
                     "best_full_sha256": base.file_hash(directory / "best_full.pt")}
            base.write_json(directory / "result.json", bn.seal(value))
            self.assertEqual(continuation.read_result(directory, "p3-full", stage_settings)["stage"],
                             "p3-full")
            (directory / "best_full.pt").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "Checkpoint hash mismatch"):
                continuation.read_result(directory, "p3-full", stage_settings)

    def test_resume_archives_failure_and_logs_to_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            directory = output / "p3-full"
            directory.mkdir()
            stage_settings = settings()
            base.write_json(directory / "stage.json", {"identity": {"settings": stage_settings}})
            (directory / "failure.json").write_text('{"error_type":"BrokenPipeError"}')
            completed = result(stage_settings)

            class Child:
                pid = 123

                def wait(self):
                    return 0

            def start(command, stdout, stderr):
                self.assertEqual(stderr, continuation.subprocess.STDOUT)
                self.assertEqual(Path(stdout.name), output / "p3-full.log")
                return Child()

            with patch.object(continuation.subprocess, "Popen", side_effect=start), \
                    patch.object(continuation, "read_result", return_value=completed):
                self.assertEqual(continuation.ensure_stage(output, "p3-full", stage_settings),
                                 completed)
            self.assertFalse((directory / "failure.json").exists())
            archived = list(directory.glob("failure.previous.*.json"))
            self.assertEqual(len(archived), 1)
            self.assertEqual(json.loads(archived[0].read_text())["error_type"], "BrokenPipeError")
            self.assertIn("p3-full", (output / "p3-full.log").read_text())


if __name__ == "__main__":
    unittest.main()
