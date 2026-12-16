"""Evaluate four strict checkpoints on one outdoor-circle validation protocol."""

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image
import torch


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize(stats):
    count, squared, absolute, signed, within2 = stats
    if count <= 0:
        raise ValueError("Empty evaluation region")
    return {
        "valid_pixels": int(count),
        "rmse_db": math.sqrt(squared / count),
        "mae_db": absolute / count,
        "bias_db": signed / count,
        "within_2db_percent": within2 / count * 100,
    }


def heatmap(values, outdoor, circle):
    """Fixed normalized-gain scale; clipping is for display only."""
    stops = np.array([
        [68, 1, 84], [65, 68, 135], [42, 120, 142],
        [34, 168, 132], [122, 209, 81], [253, 231, 37],
    ])
    scaled = np.clip(values, 0, 1)
    colors = np.stack([
        np.interp(scaled, np.linspace(0, 1, len(stops)), stops[:, channel])
        for channel in range(3)
    ], axis=-1).astype(np.uint8)
    colors[~outdoor] = [100, 116, 139]
    colors[~circle] = [13, 21, 36]
    return Image.fromarray(colors)


def main(args):
    sys.path.insert(0, str(Path(args.source_dir).resolve()))
    from config import get_config
    from data.dataloader import get_dataloaders
    from evaluate_cartesian_mamba import align_validation_split, circle_mask, load_weights
    from models import get_model
    from polar_geometry import DifferentiablePolarToCartesian
    from run_polar_radiomamba_comparison import split_signature
    from train import autocast_context

    root = Path(args.runtime_root).resolve()
    repo = Path(args.repo).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (output / "evaluation.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    original = root / "output/polar-medium-transformer-continuation"
    original_result = json.loads((original / "medium_transformer/result.json").read_text())
    polar_config = get_config(str(original / "medium_transformer/config.json"))
    polar_config.set("training.val_batch_size", args.batch_size)
    _, reference_loader = get_dataloaders(polar_config)
    if args.original_ten_percent:
        legacy_config = get_config(str(root / "output/legacy-mamba-matched-validation-20261103/legacy-config.json"))
        legacy_config.set("training.val_split", 0.1)
        _, historical_loader = get_dataloaders(legacy_config)
        historical_names = [
            historical_loader.dataset.dataset.input_filenames[i]
            for i in historical_loader.dataset.indices
        ]
        polar_indices = {
            name: i for i, name in enumerate(reference_loader.dataset.dataset.input_filenames)
        }
        reference_loader.dataset.indices = [
            polar_indices[name.removesuffix(".png") + "_unwrap.png"]
            for name in historical_names
        ]
    signature = split_signature(reference_loader)
    if not args.original_ten_percent and signature != original_result["validation_split_sha256"]:
        raise ValueError("Reference validation split changed")
    original_result = {**original_result, "validation_split_sha256": signature}
    reference_dataset = reference_loader.dataset.dataset
    names = [
        reference_dataset.input_filenames[i]
        for i in reference_loader.dataset.indices
    ]
    partition = json.loads((root / "output/polar-improvement-20261103/protocol.json").read_text())
    holdout_names = set(partition["holdout_filenames"])
    tuning_names = set(partition["tuning_filenames"])
    if args.original_ten_percent:
        holdout_names, tuning_names = set(names), set()
    if holdout_names & tuning_names or holdout_names | tuning_names != set(names):
        raise ValueError("Invalid tuning/holdout partition")
    holdout = np.array([name in holdout_names for name in names])
    expected_samples = 5624 if args.original_ten_percent else 8437
    expected_holdout = 5624 if args.original_ten_percent else 6413
    if len(names) != expected_samples or int(holdout.sum()) != expected_holdout:
        raise ValueError("Unexpected validation counts")
    selected, selected_maps = [], set()
    for position, name in enumerate(names):
        source_map = name.split("_")[0]
        if holdout[position] and source_map not in selected_maps:
            selected.append(position)
            selected_maps.add(source_map)
        if len(selected) == 3:
            break
    manifest = {
        "samples": len(names), "holdout_samples": int(holdout.sum()),
        "validation_split_sha256": signature, "precision": "FP16 AMP model; float32 wrapping/errors; float64 pooled sums",
        "metric": "RMSE in dB = sqrt(sum((prediction-target)^2 * outdoor * circle) / sum(outdoor * circle)) * 87",
        "evaluation_split": "original_cartesian_10_percent" if args.original_ten_percent else "polar_validation",
        "image_selection": "First three evaluated images in reference order, with distinct source-map prefixes; selected before inference",
        "image_samples": [
            {"position": position, "filename": names[position]}
            for position in selected
        ],
        "caveats": [
            "Image-level validation, not an untouched or map-held-out test; legacy checkpoint training membership unknown",
            "Comparison holdout was not used for fine-tuning checkpoint selection, but was part of historical model selection",
            "PMNet uses an additional transmitter-position channel and is evaluated with the repository centered-v3 input configuration; original baseline config references v4, so domain transfer may affect its result",
            "RadioUNet phase firstU follows the repository no-unwrapping configuration; checkpoint has no stage metadata",
            "Original Cartesian 10% split is reconstructed with seed42 and sorted original filenames; it is not the Transformer's held-out split and augmentation-related scenes may cross all splits",
        ],
    }
    if args.original_ten_percent:
        manifest["caveats"][1] = (
            "Original Cartesian 10% validation is not the Transformer's held-out split; "
            "evaluated images may have been used in its training"
        )
    manifest_path = output / "protocol.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Existing report evaluation uses a different protocol")
    write_json(manifest_path, manifest)
    write_json(output / "status.json", {"phase": "evaluating", "pid": os.getpid()})
    specifications = (
        ("radiounet", "RadioUNet", "radiounet-no-unwrapping.json",
         root / "output/radiounet-no-unwrapping/radiounet-no-unwrapping.pth", 1),
        ("pmnet", "PMNet v3", "pmnetv3-baseline-centered.json",
         root / "output/pmnet_v3-baseline/pmnet_v3-baseline.pt", 2),
        ("mamba", "Legacy Mamba", None,
         root / "output/mamba-no-unwrapping/mamba-no-unwrapping.pth", 1),
        ("polar_transformer", "Polar Transformer (fine-tuned)", None,
         root / "output/polar-cartesian-continuation-20261104/cartesian_only/best.pth", 1),
    )
    results = {}
    circle = circle_mask(256, 256, device)
    circle_numpy = circle[0, 0].cpu().numpy()
    for key, label, config_name, checkpoint, channels in specifications:
        digest = sha256(checkpoint)
        result_path = output / f"{key}.json"
        if result_path.exists():
            saved = json.loads(result_path.read_text())
            if saved["checkpoint_sha256"] != digest or saved["validation_split_sha256"] != signature:
                raise ValueError(f"{key}: existing evaluation identity changed")
            results[key] = saved
            continue
        if key == "polar_transformer":
            config = polar_config
            loader = reference_loader
        else:
            config = get_config(str(
                repo / "configs" / config_name if config_name else
                root / "output/legacy-mamba-matched-validation-20261103/legacy-config.json"
            ))
            config.set("data.input_dir", str(root / "data/v3/buildingMap"))
            if channels == 2:
                config.set("data.input_dirs", [
                    str(root / "data/v3/buildingMap"),
                    str(root / "data/v3/antenaPosition"),
                ])
            config.set("data.target_dir", str(root / "data/v3/gainMap"))
            config.set("data.cartesian_target_dir", str(root / "data/v3/gainMap"))
            config.set("data.cartesian_mask_dir", str(root / "data/v3/buildingMap"))
            config.set("data.polar_height", 256)
            config.set("data.polar_width", 256)
            config.set("data.cartesian_height", 256)
            config.set("data.cartesian_width", 256)
            config.set("training.val_batch_size", args.batch_size)
            config.set("training.num_workers", 4)
            config.set("training.val_split", 0.15)
            config.set("training.seed", 42)
            config.set("training.loss.cartesian_weight", 1.0)
            _, loader = get_dataloaders(config)
            align_validation_split(loader, reference_loader, original_result)
        write_json(output / f"{key}-config.json", config.as_dict())
        model = get_model(config)
        load_weights(model, checkpoint)
        model.to(device).eval()
        wrapper = DifferentiablePolarToCartesian((256, 256)).to(device)
        stats = torch.zeros(2, 5, dtype=torch.float64, device=device)
        per_image = []
        samples = []
        cursor = 0
        print(f"Evaluating {label}, params={sum(p.numel() for p in model.parameters()):,}", flush=True)
        with tempfile.TemporaryDirectory(prefix=f"{key}-quantile-", dir=output) as temp:
            error_file = Path(temp) / "absolute-errors.bin"
            count_file = 0
            with error_file.open("wb") as stream, torch.inference_mode():
                for inputs, _, targets, outdoor in loader:
                    inputs, targets, outdoor = (v.to(device) for v in (inputs, targets, outdoor))
                    with autocast_context(device, True, torch.float16):
                        predictions = model(inputs)
                    predictions = predictions.float()
                    if key == "polar_transformer":
                        predictions = wrapper(predictions)
                    if predictions.shape != targets.shape or not torch.isfinite(predictions).all():
                        raise ValueError(f"{key}: invalid predictions")
                    mask = (outdoor > 0) & circle
                    error = (predictions - targets.float()) * 87
                    groups = torch.as_tensor(holdout[cursor:cursor + len(inputs)], device=device)
                    image_count = mask.flatten(1).sum(1, dtype=torch.float64)
                    image_square = (error.square() * mask).flatten(1).sum(1, dtype=torch.float64)
                    if torch.any(image_count <= 0):
                        raise ValueError("Image has no valid pixels")
                    for index, selection in enumerate((torch.ones_like(groups), groups)):
                        selected_mask = mask & selection[:, None, None, None]
                        stats[index] += torch.stack((
                            selected_mask.sum(dtype=torch.float64),
                            (error.square() * selected_mask).sum(dtype=torch.float64),
                            (error.abs() * selected_mask).sum(dtype=torch.float64),
                            (error * selected_mask).sum(dtype=torch.float64),
                            ((error.abs() <= 2) & selected_mask).sum(dtype=torch.float64),
                        ))
                    for local in range(len(inputs)):
                        absolute = error[local][mask[local]].abs().cpu().numpy()
                        absolute.tofile(stream)
                        count_file += absolute.size
                        per_image.append({
                            "filename": names[cursor + local],
                            "holdout": bool(holdout[cursor + local]),
                            "rmse_db": math.sqrt((image_square[local] / image_count[local]).item()),
                            "valid_pixels": int(image_count[local].item()),
                        })
                        position = cursor + local
                        if position in selected:
                            rank = selected.index(position) + 1
                            if key == "mamba":
                                heatmap(targets[local, 0].cpu().numpy(), outdoor[local, 0].bool().cpu().numpy(), circle_numpy).save(output / f"sample-{rank}-ground-truth.png")
                            if key in ("mamba", "polar_transformer"):
                                image_path = output / f"sample-{rank}-{key}.png"
                                heatmap(predictions[local, 0].cpu().numpy(), outdoor[local, 0].bool().cpu().numpy(), circle_numpy).save(image_path)
                            samples.append({
                                "rank": rank, "filename": names[position],
                                "rmse_db": per_image[-1]["rmse_db"],
                            })
                    cursor += len(inputs)
                    if cursor % 1024 == 0:
                        print(f"{key}: {cursor}/{len(names)}", flush=True)
            if cursor != len(names):
                raise ValueError("Incomplete evaluation")
            aggregates = stats.cpu().tolist()
            if not args.original_ten_percent and (
                int(aggregates[0][0]) != 311725884 or int(aggregates[1][0]) != 238518945
            ):
                raise ValueError("Outdoor-circle pixel count changed")
            full = summarize(aggregates[0])
            comparison = summarize(aggregates[1])
            errors = np.memmap(error_file, dtype="float32", mode="r+", shape=(count_file,))
            flags = np.repeat(holdout, [row["valid_pixels"] for row in per_image])
            selected_errors = errors[flags]
            comparison["p95_absolute_error_db"] = float(np.percentile(selected_errors, 95, overwrite_input=True))
            del selected_errors, flags
            full["p95_absolute_error_db"] = float(np.percentile(errors, 95, overwrite_input=True))
            del errors
        # Verify the exact selected fine-tuned weights reproduce the recorded holdout.
        if key == "polar_transformer" and not args.original_ten_percent:
            previous = json.loads((root / "output/polar-cartesian-continuation-20261104/cartesian_only/result.json").read_text())
            if abs(comparison["rmse_db"] - previous["holdout_rmse_db"]) > 1e-4:
                raise ValueError("Final Transformer score does not reproduce prior holdout evaluation")
        result = {
            "status": "complete", "label": label,
            "checkpoint": str(checkpoint), "checkpoint_sha256": digest,
            "validation_split_sha256": signature,
            "parameters": sum(p.numel() for p in model.parameters()),
            "input_channels": channels,
            "full_validation": full, "comparison_holdout": comparison,
            "image_samples": samples, "per_image": per_image,
        }
        write_json(result_path, result)
        results[key] = result
        write_json(output / "status.json", {"phase": "evaluating", "completed_models": list(results), "pid": os.getpid()})
        print(f"{label}: full={full['rmse_db']:.6f}; holdout={comparison['rmse_db']:.6f}", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    summary = {"protocol": manifest, "models": {
        key: {k: v for k, v in result.items() if k != "per_image"}
        for key, result in results.items()
    }}
    write_json(output / "comparison.json", summary)
    write_json(output / "status.json", {"phase": "complete", "models": list(results)})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--runtime-root", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--original-ten-percent", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    main(args)
