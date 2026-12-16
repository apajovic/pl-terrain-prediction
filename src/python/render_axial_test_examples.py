"""Rank final axial test scenes and render matched gain and error maps."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from evaluate_cartesian_mamba import circle_mask
from evaluate_report_comparison import heatmap
import run_polar_aspp_ablation as base
import run_polar_axial_finetune as axial
import run_polar_bottleneck_ablation as bn
from run_polar_radiomamba_comparison import split_signature


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def select_scenes(scores, reference_samples):
    selected = [(row["position"], "preselected") for row in reference_samples]
    if len(selected) != 3 or any(
        scores[row["position"]]["filename"] != row["filename"] for row in reference_samples
    ):
        raise ValueError("Reference example identities do not match the test split")
    maps = {scores[position]["source_map"] for position, _ in selected}
    if len(maps) != 3:
        raise ValueError("Reference examples must come from distinct source maps")
    for position in sorted(range(len(scores)), key=lambda i: -scores[i]["rmse_db"]):
        source_map = scores[position]["source_map"]
        if source_map not in maps:
            selected.append((position, "high_error"))
            maps.add(source_map)
        if len(selected) == 6:
            return selected
    raise ValueError("Not enough distinct source maps for six examples")


def render(test_dir, output):
    root = Path.cwd()
    test = read_json(test_dir / "result.json")
    campaign = root / axial.DEFAULT_OUTPUT
    protocol = read_json(campaign / "protocol.json")
    stage_dir = campaign / test["stage"]
    stage_result = read_json(stage_dir / "result.json")
    comparison = read_json(stage_dir / "comparison.json")
    for key in ("stage", "best_global_step", "best_sha256"):
        if comparison[key] != stage_result[key]:
            raise ValueError(f"Comparison timing is from a different checkpoint: {key}")
    if test["checkpoint_sha256"] != stage_result["best_full_sha256"]:
        raise ValueError("Test checkpoint is not the selected axial checkpoint")
    payload = axial.load_payload(test_dir / "checkpoint.pt", test["checkpoint_sha256"])
    if (payload["identity"]["protocol_sha256"] != base.fingerprint(protocol)
            or payload["stage"] != test["stage"]
            or payload["step"] != stage_result["best_step"]
            or payload["global_step"] != stage_result["best_global_step"]
            or payload["global_step"] != test["global_step"]):
        raise ValueError("Checkpoint metadata differs from the training and test records")

    reference_dir = Path(base.DEFAULT_REFERENCE)
    historical = read_json(reference_dir / "protocol.json")
    cm, dm, geometry, mm, _, _ = base.load_implementations(base.DEFAULT_SOURCE, historical)
    bottleneck, sources = bn.load_bottleneck_module(mm)
    config_path = axial.ROOT / "configs/polar-axial-finetune.json"
    if sources != protocol["active_bottleneck_sources"] or base.file_hash(config_path) != protocol["config_file_sha256"]:
        raise ValueError("Model sources or configuration differ from the training protocol")
    config = read_json(config_path)
    axial.validate_config(config, read_json(reference_dir / "cartesian_only/config.json"))
    ref_path = reference_dir / "cartesian_only/best.pth"
    if base.file_hash(ref_path) != base.CHECKPOINT_SHA256:
        raise ValueError("Backbone initialization checkpoint hash mismatch")
    model, _ = bn.build_model(mm, bottleneck, cm.Config(**config),
                              torch.load(ref_path, map_location="cpu", weights_only=True),
                              axial.VARIANT)
    model.load_state_dict(payload["model"], strict=True)
    del payload

    polar_config = cm.get_config(str(root / "output/polar-medium-transformer-continuation/medium_transformer/config.json"))
    polar_config.set("training.val_batch_size", 2)
    polar_config.set("training.num_workers", 0)
    _, loader = dm.get_dataloaders(polar_config)
    legacy = cm.get_config(str(root / "output/legacy-mamba-matched-validation-20261103/legacy-config.json"))
    legacy.set("training.val_split", 0.1)
    legacy.set("training.num_workers", 0)
    _, legacy_loader = dm.get_dataloaders(legacy)
    original_names = [legacy_loader.dataset.dataset.input_filenames[i] for i in legacy_loader.dataset.indices]
    indices = {name: i for i, name in enumerate(loader.dataset.dataset.input_filenames)}
    names = [name.removesuffix(".png") + "_unwrap.png" for name in original_names]
    loader.dataset.indices = [indices[name] for name in names]
    report_protocol = read_json(root / "output/report-original-10percent-20261105/comparison.json")["protocol"]
    if (split_signature(loader) != test["split_sha256"]
            or test["split_sha256"] != report_protocol["validation_split_sha256"]
            or len(names) != test["samples"]):
        raise ValueError("Reconstructed split differs from the final test")

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model.to(device).eval()
    wrapper = geometry.DifferentiablePolarToCartesian((256, 256)).to(device)
    wrapper._build_grid(256, 768, device, torch.float32)
    circle = circle_mask(256, 256, device)
    if not torch.equal(wrapper.circle_mask.bool(), circle):
        raise ValueError("Circle mask differs from the established evaluation")
    circle_np = circle.squeeze().cpu().numpy()

    def predict(batch):
        inputs, _, targets, outdoor = batch
        inputs, targets, outdoor = (v.to(device) for v in (inputs, targets, outdoor))
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            predictions = model(inputs)
        error, mask, _ = base.cartesian_errors(predictions, targets, outdoor, wrapper)
        return targets, outdoor.bool(), error, mask

    scores = []
    with torch.inference_mode():
        for batch in loader:
            _, _, error, mask = predict(batch)
            counts = mask.flatten(1).sum(1, dtype=torch.float64).tolist()
            squared = ((error * 87).square() * mask).flatten(1).sum(1, dtype=torch.float64).tolist()
            for count, square in zip(counts, squared, strict=True):
                if count <= 0 or not math.isfinite(square):
                    raise ValueError("Invalid per-scene evaluation")
                filename = names[len(scores)]
                scores.append({"filename": filename, "source_map": filename.split("_", 1)[0],
                               "rmse_db": math.sqrt(square / count), "valid_pixels": int(count)})
            if len(scores) % 1024 == 0:
                print(f"Scored {len(scores)}/{len(names)} scenes", flush=True)

        valid = sum(row["valid_pixels"] for row in scores)
        pooled = math.sqrt(sum(row["rmse_db"] ** 2 * row["valid_pixels"] for row in scores) / valid)
        if (len(scores) != len(names) or valid != test["valid_pixels"]
                or not math.isclose(pooled, test["rmse_db"], abs_tol=1e-5)):
            raise ValueError(f"Scene scoring did not reproduce the saved test: {pooled:.6f} dB")

        selected = select_scenes(scores, report_protocol["image_samples"])
        slots = {position: (rank, group) for rank, (position, group) in enumerate(selected, 1)}
        starts = sorted({position - position % loader.batch_size for position in slots})
        batches = [range(start, min(start + loader.batch_size, len(names))) for start in starts]
        selected_loader = DataLoader(loader.dataset, batch_sampler=batches)
        output.mkdir(parents=True, exist_ok=False)
        examples = []
        for positions, batch in zip(batches, selected_loader, strict=True):
            targets, outdoor, errors, mask = predict(batch)
            for local, position in enumerate(positions):
                if position not in slots:
                    continue
                rank, group = slots[position]
                target = targets[local, 0].cpu().numpy()
                error = errors[local, 0].cpu().numpy()
                outdoor_map = outdoor[local, 0].cpu().numpy()
                score = scores[position]
                valid_mask = mask[local, 0].bool().cpu().numpy()
                rerendered_rmse = math.sqrt(((error[valid_mask] * 87) ** 2).mean(dtype="float64"))
                if not math.isclose(rerendered_rmse, score["rmse_db"], abs_tol=1e-5):
                    raise ValueError(f"Rendered score changed for {score['filename']}")
                for suffix, values in (
                    ("ground-truth", target),
                    ("axial-attention", target + error),
                    ("absolute-error", abs(error) * 87 / 10),
                ):
                    heatmap(values, outdoor_map, circle_np).save(output / f"sample-{rank}-{suffix}.png")
                examples.append({"rank": rank, "group": group, **score})

    progress = []
    for stage in ("p3-full", "p4-cont-0001", "p4-cont-0004", "p4-cont-0008", test["stage"]):
        record = read_json(campaign / stage / "result.json")
        progress.append({"global_step": record["best_global_step"], "rmse_db": record["tuning"]["rmse_db"]})
    base.write_json(output / "examples.json", {
        "test": {key: value for key, value in test.items() if key != "reference"},
        "timing": comparison["inference_timing"],
        "progress": progress,
        "examples": sorted(examples, key=lambda row: row["rank"]),
    })
    base.write_json(output / "per-scene.json", scores)
    print(f"Rendered {len(examples)} scenes; verified pooled test RMSE {pooled:.6f} dB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.test_dir, args.output)
