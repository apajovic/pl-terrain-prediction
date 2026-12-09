"""Frozen-weight, validation-only probes of distance, feedback, state and core seams."""

import hashlib
import json
import math
from pathlib import Path
import random

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .. import cli
from .data import RolloutDataset
from .model import PolarBandNet, RolloutState


OUTPUT = cli.EXPERIMENT / "artifacts" / "pathloss-rollout-v1-suite" / "failure_diagnostics"


def stratified_names(names, per_group=4):
    groups = {}
    for name in sorted(names):
        group, transmitter = Path(name).stem.split("_")[:2]
        transmitters = groups.setdefault(group, {})
        previous = transmitters.get(transmitter)
        if previous is None or (len(name), name) < (len(previous), previous):
            transmitters[transmitter] = name
    generator = random.Random(42)
    selected = []
    for group in sorted(groups):
        candidates = sorted(groups[group].values())
        selected.extend(generator.sample(candidates, min(per_group, len(candidates))))
    return selected


class Statistics:
    def __init__(self):
        self.regions = {}

    def add(self, name, prediction, target, mask):
        chosen = mask.bool()
        p, t = prediction[chosen].double() * 87, target[chosen].double() * 87
        if not torch.isfinite(p).all() or not torch.isfinite(t).all():
            raise FloatingPointError("Nonfinite diagnostic prediction/target")
        error = p - t
        values = torch.stack((error.new_tensor(error.numel()), error.sum(), error.square().sum(),
                              error.abs().sum(), p.sum(), t.sum()))
        self.regions.setdefault(name, torch.zeros(6, dtype=torch.float64)).add_(values.cpu())

    def result(self):
        result = {}
        for name, sums in self.regions.items():
            count, signed, squared, absolute, pred, target = sums.tolist()
            if count == 0:
                result[name] = {"pixels": 0}
                continue
            bias = signed / count
            result[name] = {
                "pixels": int(count), "rmse_db": math.sqrt(squared / count),
                "mean_gain_error_db": bias, "mae_db": absolute / count,
                "bias_removed_rmse_db_oracle_diagnostic": math.sqrt(max(0, squared / count - bias ** 2)),
                "mean_prediction_db_relative_to_encoding_zero": pred / count,
                "mean_truth_db_relative_to_encoding_zero": target / count,
            }
        return result


def instrumented_rollout(model, inputs, target=None, intervention="native"):
    state = model.initial_state(inputs)
    radius = inputs.shape[-2] - 1
    outputs, traces = [], []
    for start in range(0, radius, model.core):
        if start == 64 and intervention in ("feedback_plus_1db_at64", "feedback_minus_1db_at64"):
            sign = 1 if intervention == "feedback_plus_1db_at64" else -1
            state.feedback = state.feedback + (sign / 87) * state.available
        if start >= 64 and intervention == "reset_outer_hidden":
            state.hidden = torch.zeros_like(state.hidden)
        if start >= 64 and intervention == "remove_outer_feedback":
            state.feedback = torch.zeros_like(state.feedback)
            state.available = torch.zeros_like(state.available)
        if start >= 64 and intervention == "oracle_outer_feedback":
            if target is None:
                raise ValueError("Oracle feedback probe explicitly requires diagnostic targets")
            state.feedback = target[:, 0, start - model.halo:start] * state.available
        lo, hi = max(0, start - model.halo), min(radius, start + model.core + model.halo)
        window = F.pad(inputs[:, :, lo:hi], (0, 0, max(0, model.halo - start),
                                            max(0, start + model.core + model.halo - radius)))
        local, features = model.encode(window, state.feedback, state.available)
        core_local = local[:, :, model.halo:model.halo + model.core]
        core_features = features[:, :, model.halo:model.halo + model.core]
        hidden = model.update(core_features, state.hidden)
        change = (hidden - state.hidden).square().mean().sqrt().item()
        if intervention == "decode_with_terrain_halo":
            prediction = model.decode(local, features, hidden)[:, :, model.halo:model.halo + model.core]
        else:
            prediction = model.decode(core_local, core_features, hidden)
        valid = window[:, 1:2, model.halo:model.halo + model.core] >= 1 - 1e-6
        valid = valid & (window[:, :1, model.halo:model.halo + model.core] <= 0)
        available = valid[:, 0, -model.halo:].to(prediction)
        traces.append({"start_row": start, "hidden_rms": hidden.square().mean().sqrt().item(),
                       "hidden_change_rms": change, "hidden_near_limit_fraction": (hidden.abs() > 0.95).float().mean().item(),
                       "feedback_available_fraction": state.available.mean().item()})
        state = RolloutState(hidden, prediction[:, 0, -model.halo:] * available, available, start + model.core)
        outputs.append(prediction)
    prediction = torch.cat(outputs, 2)
    return torch.cat((prediction, prediction[:, :, -1:]), 2), traces


def score_prediction(statistics, polar, batch, geometry):
    cart = geometry.to_cartesian(polar.float())
    radius = geometry.cart_radius.to(cart)[None]
    statistics.add("in_extent", cart, batch["cart_target"], batch["cart_mask"] * (radius >= 32) * (radius < 64))
    statistics.add("beyond_extent", cart, batch["cart_target"], batch["cart_mask"] * (radius >= 64) * (radius < 128))
    for start in range(0, geometry.radius, 8):
        mask = batch["cart_mask"] * (radius >= start) * (radius < start + 8)
        statistics.add(f"cart_band_{start:03d}", cart, batch["cart_target"], mask)
    rows = geometry.radii.to(polar)[None, None, :, None]
    known_range = (rows >= 32) & (rows < 64)
    outer = (rows >= 64) & (rows < 128)
    edge = (rows.remainder(8) == 0) | (rows.remainder(8) == 7)
    for label, region in (("in_extent", known_range), ("beyond_extent", outer)):
        for part, selected in (("edge", edge), ("interior", ~edge)):
            mask = batch["polar_mask"] * region * selected
            statistics.add(f"polar_{label}_{part}", polar, batch["polar_target"], mask)
        radial_error = (polar[:, :, 1:] - polar[:, :, :-1]) - (
            batch["polar_target"][:, :, 1:] - batch["polar_target"][:, :, :-1])
        valid = batch["polar_mask"][:, :, 1:] * batch["polar_mask"][:, :, :-1] * region[:, :, 1:]
        seam = rows[:, :, 1:].remainder(8) == 0
        for part, selected in (("seam", seam), ("interior", ~seam)):
            statistics.add(f"polar_gradient_{label}_{part}", radial_error, torch.zeros_like(radial_error), valid * selected)


@torch.inference_mode()
def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for these frozen validation probes")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    OUTPUT.mkdir(parents=True, exist_ok=True)
    result = {"status": "running", "split": "validation_only", "weight_updates": 0,
              "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "note": "Inference interventions are sensitivity probes, not retrained architectures or deployable corrections",
              "models": {}}
    for label in ("oneshot", "multishot"):
        run = cli.EXPERIMENT / "artifacts" / f"pathloss-rollout-v1-{label}-seed42"
        checkpoint_path = run / "best.pt"
        signature = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        config, manifest = checkpoint["config"], checkpoint["manifest"]
        names = stratified_names(manifest["splits"]["validation"])
        source = RolloutDataset(names, config["data"], 256)
        model = PolarBandNet(**config["model"]).cuda().eval().requires_grad_(False)
        model.load_state_dict(checkpoint["model"], strict=True)
        statistics = {}
        traces = []
        prefix_differences = []
        for batch in DataLoader(source, batch_size=8, num_workers=4, pin_memory=True):
            batch = cli.to_device(batch, "cuda")
            inputs = batch["inputs"]
            if label == "multishot":
                native, trace = instrumented_rollout(model, inputs)
                difference = (native - model(inputs)).abs().max().item()
                if difference > 1e-6:
                    raise ValueError(f"Instrumented rollout changed native prediction: {difference}")
                traces.append(trace)
            else:
                native = model(inputs)
            predictions = {"native": native}
            capped = inputs.clone()
            capped[:, 2:3].clamp_(max=63 / 128)
            predictions["radius_capped_at_training_max"] = model(capped)
            zero_terrain = inputs.clone()
            zero_terrain[:, :1] = 0
            predictions["remove_terrain_heights"] = model(zero_terrain)
            short = inputs[:, :, :65].clone()
            short[:, :2, 64:] = 0
            prefix_differences.append((model(short)[:, :, :56] - native[:, :, :56]).abs().max().item())
            if label == "multishot":
                for intervention in ("oracle_outer_feedback", "remove_outer_feedback", "reset_outer_hidden", "decode_with_terrain_halo",
                                     "feedback_plus_1db_at64", "feedback_minus_1db_at64"):
                    predictions[intervention], _ = instrumented_rollout(model, inputs, batch["polar_target"], intervention)
            for name, prediction in predictions.items():
                stats = statistics.setdefault(name, Statistics())
                score_prediction(stats, prediction, batch, source.geometry)
                if name.startswith("feedback_"):
                    cart_change = source.geometry.to_cartesian(prediction.float() - native.float())
                    radius = source.geometry.cart_radius.to(cart_change)[None]
                    for start in range(64, 128, 8):
                        mask = batch["cart_mask"] * (radius >= start) * (radius < start + 8)
                        stats.add(f"response_to_single_1db_perturbation_band_{start}", cart_change,
                                  torch.zeros_like(cart_change), mask)
        trace_summary = []
        if traces:
            for index in range(len(traces[0])):
                trace_summary.append({key: sum(batch[index][key] for batch in traces) / len(traces)
                                      for key in traces[0][index]})
        model_result = {"checkpoint_sha256": signature, "samples": len(names),
                        "terrain_groups": len({name.split('_', 1)[0] for name in names}),
                        "selection": "Seed-42 stratified, up to 4 distinct transmitters per validation terrain; prefer unaugmented files",
                        "filenames": names, "methods": {name: stats.result() for name, stats in statistics.items()},
                        "state_traces_batch_means": trace_summary,
                        "short_vs_long_prefix_max_difference_normalized_excluding_last8rows": max(prefix_differences)}
        if hashlib.sha256(checkpoint_path.read_bytes()).hexdigest() != signature:
            raise ValueError("Frozen checkpoint changed")
        result["models"][label] = model_result
        cli.write_json(OUTPUT / "validation_probes.json", result)
        print(json.dumps({"model": label, "samples": len(names), "terrain_groups": model_result["terrain_groups"],
                          "beyond_extent": {name: stats["beyond_extent"] for name, stats in model_result["methods"].items()},
                          "prefix_difference": max(prefix_differences)}), flush=True)
    result["status"] = "complete"
    cli.write_json(OUTPUT / "validation_probes.json", result)
    print(json.dumps({"status": "complete", "saved": str(OUTPUT / "validation_probes.json")}), flush=True)


if __name__ == "__main__":
    main()
