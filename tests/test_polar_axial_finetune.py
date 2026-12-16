import copy
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src", "python"))

from models import polar_bottlenecks, polar_hybrid
from polar_geometry import DifferentiablePolarToCartesian
import run_polar_aspp_ablation as base
import run_polar_axial_finetune as runner
import run_polar_bottleneck_ablation as bn


class Config:
    def get(self, name, default=None):
        if name == "model.params":
            return {
                "widths": [8, 16, 16, 16], "depths": [1, 1, 1, 1],
                "context_routing": "parallel", "multiscale_context": "polar_aspp",
                "global_mixer": "transformer", "aspp_rate": 4, "transformer_layers": 2,
                "transformer_heads": 4, "transformer_mlp_ratio": 3, "dropout_rate": 0.05,
                "transformer_independent_init": True,
            }
        if name == "bottlenecks":
            return {"axial_attention": {"depth": 2, "heads": 4, "dropout": 0.05}}
        return default


DEVICE = torch.device("cpu")
ACC = 2


def make_model():
    reference = polar_hybrid.PolarHybridUNet(Config()).state_dict()
    model, _ = bn.build_model(polar_hybrid, polar_bottlenecks, Config(), reference,
                              "axial_attention")
    return model


def make_data():
    generator = torch.Generator().manual_seed(7)
    dataset = [(torch.randn(1, 32, 96, generator=generator), torch.zeros(1, 32, 96),
                torch.rand(1, 16, 16, generator=generator), torch.ones(1, 16, 16))
               for _ in range(6)]
    return dataset, DataLoader(dataset[:2], batch_size=2, shuffle=False)


def settings(trainable="context", lrs=None, steps=4, interval=2, schedule="constant",
             warmup=0, early_stop=None):
    return {"parent": "test", "trainable": trainable, "lrs": lrs or {"context": 1e-3},
            "steps": steps, "interval": interval, "schedule": schedule, "warmup": warmup,
            "warmup_groups": None, "final_scale": 0.0, "plateau_patience": 4,
            "plateau_factor": 0.5, "early_stop_patience": early_stop, "min_lr": 1e-6,
            "scaler": {"init_scale": 1024.0, "growth_interval": 2000},
            "max_consecutive_amp_skips": 2}


def make_parent():
    """Context-only parent emulating the axial ablation last.pt payload."""
    base.seed_everything(0)
    model = make_model()
    dataset, _ = make_data()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=1e-5, weight_decay=5e-5)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    order = base.TrainingOrder(len(dataset), 42)
    base.train_update(model, dataset, order, optimizer, scaler,
                      DifferentiablePolarToCartesian((16, 16)), DEVICE, accumulation=ACC)
    payload = {"format_version": 1, "step": 10000, "identity": {"variant": "axial_attention"},
               "model": copy.deepcopy(model.state_dict()),
               "optimizer": copy.deepcopy(optimizer.state_dict()),
               "scaler": scaler.state_dict(), "order": order.state_dict(),
               "rng": base.capture_rng()}
    return runner.adapt_ablation_payload(payload, make_model()), optimizer, model


class FineTuneTests(unittest.TestCase):
    def setUp(self):
        self.scratch = Path(tempfile.mkdtemp(prefix=".tmp-axial-finetune-test-", dir=ROOT))
        self.wrapper = DifferentiablePolarToCartesian((16, 16))
        self.dataset, self.loader = make_data()

    def tearDown(self):
        shutil.rmtree(self.scratch, ignore_errors=True)

    def run_stage(self, name, stage_settings, parent, identity=None, log=lambda _: None):
        base.seed_everything(1)
        model = make_model()
        return runner.run_stage(
            name, stage_settings, identity or {"stage": name, "settings": stage_settings}, model,
            parent, self.dataset, self.loader, self.wrapper, DEVICE, self.scratch / name,
            log=log, accumulation=ACC), model

    def test_trainable_scopes_and_group_lrs(self):
        model = make_model()
        expected = {"context": {"context"}, "context_decoder": {"context", "decoder_head"},
                    "all": {"context", "decoder_head", "encoder"}}
        for scope, groups in expected.items():
            with self.subTest(scope=scope):
                counts = runner.set_trainable(model, scope)
                for name, parameter in model.named_parameters():
                    self.assertEqual(parameter.requires_grad, runner.group_of(name) in groups, name)
                self.assertEqual(sum(c["parameters"] for c in counts.values()),
                                 sum(p.numel() for p in model.parameters()))
                lrs = {g: 10.0 ** -(i + 3) for i, g in enumerate(runner.GROUPS) if g in groups}
                optimizer, names = runner.build_optimizer(model, lrs)
                self.assertEqual([g["name"] for g in optimizer.param_groups],
                                 [g for g in runner.GROUPS if g in groups])
                for group in optimizer.param_groups:
                    self.assertEqual(group["lr"], lrs[group["name"]])
                    self.assertEqual(len(group["params"]), len(names[group["name"]]))
                with self.assertRaises(ValueError):
                    runner.build_optimizer(model, {"context": 1e-4})  if scope != "context" else \
                        runner.build_optimizer(model, {"context": 1e-4, "encoder": 1e-6})

    def test_schedule_warmup_plateau_min_scale_early_stop_and_cosine(self):
        schedule = runner.Schedule("plateau", 100, warmup=4, warmup_groups=("decoder_head",),
                                   patience=2, factor=0.5, early_stop=5, min_scale=0.3)
        self.assertEqual(schedule.factor_for("decoder_head", 0), 0.25)
        self.assertEqual(schedule.factor_for("decoder_head", 3), 1.0)
        self.assertEqual(schedule.factor_for("context", 0), 1.0)
        schedule.initialize(1.0)
        self.assertFalse(schedule.observe(0.9, 1))
        results = [schedule.observe(0.95, step) for step in range(2, 7)]
        self.assertEqual(results, [False, False, False, False, True])
        self.assertEqual(schedule.scale, 0.3)  # 1 -> 0.5 -> clamped 0.3
        self.assertEqual([r["to"] for r in schedule.reductions], [0.5, 0.3])
        cosine = runner.Schedule("cosine", 10, final_scale=0.1)
        self.assertAlmostEqual(cosine.factor_for("context", 0), 1.0)
        self.assertAlmostEqual(cosine.factor_for("context", 5), 0.55)
        self.assertAlmostEqual(cosine.factor_for("context", 10), 0.1)

    def test_context_state_is_carried_and_new_groups_start_fresh(self):
        parent, parent_optimizer, parent_model = make_parent()
        model = make_model()
        model.load_state_dict(parent["model"])
        runner.set_trainable(model, "context_decoder")
        optimizer, names = runner.build_optimizer(model, {"context": 1e-4, "decoder_head": 1e-5})
        carried = runner.carry_optimizer_state(
            optimizer, model, runner.named_optimizer_state(parent["optimizer"],
                                                           parent["param_names"]))
        self.assertEqual(carried, names["context"])
        source = dict(parent_model.named_parameters())
        params = dict(model.named_parameters())
        for name in names["context"]:
            expected = parent_optimizer.state[source[name]]
            actual = optimizer.state[params[name]]
            self.assertTrue(torch.equal(actual["exp_avg"], expected["exp_avg"]))
            self.assertTrue(torch.equal(actual["exp_avg_sq"], expected["exp_avg_sq"]))
            self.assertEqual(float(actual["step"]), float(expected["step"]))
        for name in names["decoder_head"]:
            self.assertNotIn(params[name], optimizer.state)

    def test_phase_transitions_freeze_load_and_warm_up_new_groups(self):
        parent, _, _ = make_parent()
        first, model = self.run_stage("pilot", settings(), parent)
        self.assertEqual(first["successful_updates"], 4)
        for key, value in model.state_dict().items():
            if not key.startswith("context."):
                self.assertTrue(torch.equal(value, parent["model"][key]), key)
        payload = runner.load_payload(self.scratch / "pilot" / "best_full.pt")
        self.assertEqual(payload["step"], first["best_step"])
        self.assertEqual(payload["global_step"], 10000 + first["best_step"])
        child_parent = runner.stage_parent(payload)
        decoder_settings = settings("context_decoder", {"context": 1e-3, "decoder_head": 1e-4},
                                    warmup=4)
        second, model = self.run_stage("decoder", decoder_settings, child_parent)
        record = (self.scratch / "decoder" / "carried_optimizer_state.json").read_text()
        self.assertIn('"fresh_groups": [\n    "decoder_head"\n  ]', record)
        history = runner.load_payload(self.scratch / "decoder" / "last.pt")["history"]
        lrs = history[1]["updates"][0]["lrs"]
        self.assertAlmostEqual(lrs["decoder_head"], 1e-4 / 4)
        self.assertAlmostEqual(lrs["context"], 1e-3)
        changed = {runner.group_of(k) for k, v in model.state_dict().items()
                   if not torch.equal(v, payload["model"][k])}
        # best weights are loaded at the end; encoder must be untouched either way
        self.assertNotIn("encoder", changed)
        self.assertEqual(second["start_global_step"], 10000 + first["best_step"])

    def test_exact_resume_matches_uninterrupted_run(self):
        parent, _, _ = make_parent()
        stage_settings = settings("all", {"context": 1e-3, "decoder_head": 1e-4,
                                          "encoder": 1e-5}, steps=4, interval=2, warmup=2)
        reference, _ = self.run_stage("straight", stage_settings, parent)
        reference_last = runner.load_payload(self.scratch / "straight" / "last.pt")
        original = runner.train_update
        calls = {"count": 0}

        def interrupted(*args, **kwargs):
            calls["count"] += 1
            if calls["count"] == 3:
                raise KeyboardInterrupt
            return original(*args, **kwargs)

        identity = {"stage": "straight", "settings": stage_settings}
        with patch.object(runner, "train_update", interrupted):
            with self.assertRaises(KeyboardInterrupt):
                self.run_stage("resumed", stage_settings, parent, identity)
        with self.assertRaises(ValueError):
            self.run_stage("resumed", stage_settings, parent, {**identity, "stage": "changed"})
        resumed, _ = self.run_stage("resumed", stage_settings, parent, identity)
        resumed_last = runner.load_payload(self.scratch / "resumed" / "last.pt")
        self.assertEqual(base.state_hash(resumed_last["model"]),
                         base.state_hash(reference_last["model"]))
        self.assertEqual(base.checkpoint_integrity(resumed_last["optimizer"]),
                         base.checkpoint_integrity(reference_last["optimizer"]))
        self.assertEqual(resumed_last["order"]["consumed_sha256"],
                         reference_last["order"]["consumed_sha256"])
        self.assertEqual(resumed["tuning_curve"], reference["tuning_curve"])
        self.assertEqual(resumed["selected_state_sha256"], reference["selected_state_sha256"])
        with self.assertRaises(ValueError):
            self.run_stage("resumed", stage_settings, parent, {**identity, "stage": "changed"})

    def test_amp_overflow_is_skipped_not_counted_and_unscaled_nan_fails(self):
        model = make_model()
        runner.set_trainable(model, "context")
        optimizer, _ = runner.build_optimizer(model, {"context": 1e-3})
        parameter = next(p for p in model.parameters() if p.requires_grad)
        handle = parameter.register_hook(lambda grad: torch.full_like(grad, float("nan")))
        before = copy.deepcopy(model.state_dict())
        scaler = torch.amp.GradScaler("cpu", init_scale=1024.0, enabled=True)
        order = base.TrainingOrder(len(self.dataset), 42)
        details = runner.train_update(model, self.dataset, order, optimizer, scaler,
                                      self.wrapper, DEVICE, accumulation=ACC)
        self.assertTrue(details["skipped"])
        self.assertLess(scaler.get_scale(), 1024.0)
        self.assertEqual(base.state_hash(model.state_dict()), base.state_hash(before))
        disabled = torch.amp.GradScaler("cpu", enabled=False)
        with self.assertRaises(FloatingPointError):
            runner.train_update(model, self.dataset, order, optimizer, disabled, self.wrapper,
                                DEVICE, accumulation=ACC)
        handle.remove()
        details = runner.train_update(model, self.dataset, order, optimizer, scaler,
                                      self.wrapper, DEVICE, accumulation=ACC)
        self.assertFalse(details["skipped"])
        self.assertIn("context", details["group_gradient_norms"])

    def test_ablation_parent_and_config_validation(self):
        parent, _, _ = make_parent()
        self.assertEqual(parent["trainable_groups"], ["context"])
        self.assertEqual(parent["global_step"], 10000)
        with self.assertRaises(ValueError):
            runner.adapt_ablation_payload({"format_version": 1, "step": 9999,
                                           "identity": {"variant": "axial_attention"}},
                                          make_model())
        import json
        value = json.loads(Path(ROOT, "configs", "polar-axial-finetune.json").read_text())
        reference = copy.deepcopy(value)
        reference["model"]["params"].pop("context_routing")
        runner.validate_config(value, reference)
        for path, changed in ((("training", "grad_accum_steps"), 8),
                              (("model", "params", "depths"), [1, 1, 1, 1]),
                              (("bottlenecks", "axial_attention", "depth"), 2)):
            invalid = copy.deepcopy(value)
            target = invalid
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = changed
            with self.assertRaises(ValueError):
                runner.validate_config(invalid, reference)


if __name__ == "__main__":
    unittest.main()
