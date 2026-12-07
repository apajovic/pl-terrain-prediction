"""Render a self-contained, measured three-slide deck without training anything."""

import argparse
import base64
import hashlib
from html import escape
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

from src.python.metrics import rmse_to_dB

from . import cli
from .data import CompletionDataset, discover_pairs, load_image, scene_group, validate_manifest
from .geometry import centered_crop
from .model import PolarCompletionNet
from .objective import reconstruct


GAIN_COLORS = ("#440154", "#3b528b", "#21918c", "#5ec962", "#fde725")
ERROR_COLORS = ("#fff7ec", "#fee8c8", "#fdbb84", "#e34a33", "#7f0000")
PANEL_LABELS = ("Terrain", "Known center only", "Ground truth", "Completed map", "Absolute error")
ERROR_LIMIT_DB = 30.0


def select_examples(records, quantiles=(0.1, 0.3, 0.5, 0.7, 0.9)):
    ordered = sorted(records, key=lambda row: (row["rmse_db"], row["name"]))
    if len({scene_group(row["name"]) for row in ordered}) < len(quantiles):
        raise ValueError("Not enough distinct held-out terrains for the requested examples")
    selected, used = [], set()
    for quantile in quantiles:
        if not 0 <= quantile <= 1:
            raise ValueError("Example quantiles must be in [0, 1]")
        target = round(quantile * (len(ordered) - 1))
        index = min(
            (i for i, row in enumerate(ordered) if scene_group(row["name"]) not in used),
            key=lambda i: (abs(i - target), i),
        )
        row = dict(ordered[index], requested_percentile=100 * quantile,
                   actual_percentile=100 * index / (len(ordered) - 1))
        selected.append(row)
        used.add(scene_group(row["name"]))
    return selected


def colorize(values, colors):
    if not np.isfinite(values).all():
        raise ValueError("Cannot render nonfinite map values")
    anchors = np.array([[int(color[i:i + 2], 16) for i in (1, 3, 5)] for color in colors])
    locations = np.linspace(0, 1, len(anchors))
    clipped = np.clip(values, 0, 1)
    return np.stack([np.interp(clipped, locations, anchors[:, i]) for i in range(3)], axis=-1).round().astype(np.uint8)


def render_panels(terrain, target, prediction, known, inner_mask, score_mask, valid, inner_radius):
    side = terrain.shape[0]
    yy, xx = np.mgrid[:side, :side]
    radius = np.hypot(yy - side // 2, xx - side // 2)
    circle = (radius < side // 2) & (valid > 0)
    buildings = (terrain > 0) & circle
    visible = circle & ~buildings
    checker = np.where(((xx + yy) // 8 % 2)[..., None] == 0, [228, 233, 239], [243, 246, 249]).astype(np.uint8)
    background = np.full((side, side, 3), [233, 238, 243], dtype=np.uint8)
    terrain_rgb = np.full_like(background, [247, 249, 251])
    terrain_rgb[buildings] = [32, 44, 61]
    terrain_rgb[~circle] = background[~circle]
    panels = {"Terrain": terrain_rgb}
    for label, values in (("Known center only", known), ("Ground truth", target), ("Completed map", prediction)):
        rgb = background.copy()
        rgb[visible] = colorize(values, GAIN_COLORS)[visible]
        rgb[buildings] = [32, 44, 61]
        if label == "Known center only":
            missing = visible & ~(inner_mask > 0)
            rgb[missing] = checker[missing]
        panels[label] = rgb
    error_db = np.abs(prediction - target) * rmse_to_dB(1.0)
    error_rgb = background.copy()
    scored = score_mask > 0
    error_rgb[scored] = colorize(error_db / ERROR_LIMIT_DB, ERROR_COLORS)[scored]
    error_rgb[buildings] = [32, 44, 61]
    panels["Absolute error"] = error_rgb
    images = {}
    for label, rgb in panels.items():
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        center = side // 2
        box = (center - inner_radius, center - inner_radius, center + inner_radius, center + inner_radius)
        for start in range(0, 360, 18):
            draw.arc(box, start, start + 11, fill="#182235", width=3)
            draw.arc(box, start, start + 11, fill="#ffd166", width=1)
        draw.line((center - 3, center, center + 3, center), fill="white", width=1)
        draw.line((center, center - 3, center, center + 3), fill="white", width=1)
        images[label] = image
    return images


@torch.inference_mode()
def score_test_cases(model, source, config, device):
    loader = DataLoader(
        source, batch_size=config["training"]["batch_size"],
        num_workers=config["training"]["num_workers"], pin_memory=device.type == "cuda",
    )
    records, squared_total, count_total = [], 0.0, 0
    for batch in loader:
        batch = cli.to_device(batch, device)
        prediction = reconstruct(model(batch["inputs"]), batch, source.geometry)
        if not torch.isfinite(prediction).all():
            raise ValueError("Nonfinite checkpoint predictions")
        error = (prediction - batch["cart_target"]).square() * batch["cart_mask"]
        sums = error.flatten(1).sum(1, dtype=torch.float64).cpu().tolist()
        counts = batch["cart_mask"].flatten(1).sum(1).cpu().tolist()
        for name, squared, count in zip(batch["name"], sums, counts):
            if count <= 0:
                raise ValueError(f"Empty evaluation annulus: {name}")
            records.append({"name": name, "valid_pixels": int(count),
                            "rmse_db": rmse_to_dB(math.sqrt(squared / count))})
            squared_total += squared
            count_total += int(count)
    return records, math.sqrt(squared_total / count_total)


def terrain_for_case(source, name):
    config = source.config
    size = config["canonical_side"]
    terrain = load_image(Path(config["terrain_dir"]) / name, size)
    center = (size // 2, size // 2)
    if config.get("transmitter_dir"):
        antenna = load_image(Path(config["transmitter_dir"]) / name, size, nearest=True)
        positions = torch.nonzero(antenna[0] > 0)
        if positions.shape[0] != 1:
            raise ValueError("Expected one transmitter in visualization")
        center = tuple(int(value) for value in positions[0])
    return centered_crop(terrain, source.geometry.side, center)


@torch.inference_mode()
def export_examples(model, source, selected, output, device, batch_size):
    indices = {name: index for index, name in enumerate(source.names)}
    examples = []
    for number, record in enumerate(selected, 1):
        index = indices[record["name"]]
        sample = source[index]
        start = index // batch_size * batch_size
        # Preserve evaluation batch companions and shape for numerical reproducibility.
        companions = [source[i] for i in range(start, min(start + batch_size, len(source)))]
        batch = next(iter(DataLoader(companions, batch_size=len(companions))))
        batch = cli.to_device(batch, device)
        prediction = reconstruct(model(batch["inputs"]), batch, source.geometry)[index - start, 0].cpu().numpy()
        terrain, valid = terrain_for_case(source, record["name"])
        arrays = {
            "terrain": terrain[0].numpy(), "target": sample["cart_target"][0].numpy(),
            "prediction": prediction, "known": sample["inner_cart"][0].numpy(),
            "inner_mask": sample["inner_mask"][0].numpy(),
            "score_mask": sample["cart_mask"][0].numpy(), "valid": valid[0].numpy(),
        }
        error = prediction - arrays["target"]
        selected_pixels = arrays["score_mask"] > 0
        rmse_db = rmse_to_dB(float(np.sqrt(np.mean(error[selected_pixels].astype(np.float64) ** 2))))
        if not math.isclose(rmse_db, record["rmse_db"], rel_tol=1e-4, abs_tol=0.005):
            raise ValueError("Exported case differs from the ranked checkpoint prediction")
        images = render_panels(**arrays, inner_radius=source.inner_radius)
        metadata = {**record, "rmse_db": rmse_db, "images": []}
        metadata["display_clipped_prediction_fraction"] = float(
            np.mean((prediction[selected_pixels] < 0) | (prediction[selected_pixels] > 1))
        )
        metadata["error_above_colorbar_fraction"] = float(
            np.mean(np.abs(error[selected_pixels]) * rmse_to_dB(1) > ERROR_LIMIT_DB)
        )
        np.savez_compressed(output / f"case-{number:02d}.npz", **arrays)
        for label, image in images.items():
            path = output / f"case-{number:02d}-{label.lower().replace(' ', '-')}.png"
            image.save(path)
            metadata["images"].append({
                "label": label, "file": path.name,
                "uri": "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii"),
            })
        examples.append(metadata)
    return examples


def line_chart(history, metric, color, label, best_epoch):
    values = [metric(row) for row in history]
    low, high = min(values), max(values)
    margin = max((high - low) * 0.12, high * 0.02, 0.001)
    low, high = max(0, low - margin), high + margin
    def point(index, value):
        return 62 + 540 * index / max(1, len(values) - 1), 185 - 150 * (value - low) / (high - low)
    path = " ".join(f"{x:.2f},{y:.2f}" for x, y in (point(i, value) for i, value in enumerate(values)))
    grid = "".join(
        f'<path d="M62 {point(0,v)[1]:.2f}H602" stroke="#e1e8ef"/>'
        f'<text x="51" y="{point(0,v)[1]+5:.2f}" text-anchor="end">{v:.3g}</text>'
        for v in np.linspace(low, high, 4)
    )
    best_x, best_y = point(best_epoch - 1, values[best_epoch - 1])
    return f'''<svg viewBox="0 0 640 225" role="img" aria-label="{escape(label)}">
<g font-family="Segoe UI, sans-serif" font-size="14" fill="#617287">{grid}
<text x="62" y="216">Epoch 1</text><text x="602" y="216" text-anchor="end">Epoch {len(values)}</text>
<text x="62" y="18" fill="#21384d" font-size="16" font-weight="600">{escape(label)}</text></g>
<path d="M{best_x:.2f} 30V185" stroke="#e2aa32" stroke-dasharray="5 5"/>
<polyline points="{path}" fill="none" stroke="{color}" stroke-width="3"/>
<circle cx="{best_x:.2f}" cy="{best_y:.2f}" r="5" fill="#e2aa32" stroke="white" stroke-width="2"/>
</svg>'''


def build_html(config, result, history, examples, parameters, checkpoint_hash, split_sizes):
    if len(examples) != 5 or any(len(case["images"]) != 5 for case in examples):
        raise ValueError("The deck requires exactly five sets of five image panels")
    best = min(history, key=lambda row: row["validation"]["metrics"]["network"]["annulus"]["rmse_normalized"])
    metric = lambda stage, name: rmse_to_dB(result[stage]["metrics"][name]["annulus"]["rmse_normalized"])
    rows = "".join(
        f'<tr><th scope="row">{name}</th><td>{metric("in-scale", key):.2f}</td><td>{metric("transfer", key):.2f}</td></tr>'
        for key, name in (("network", "Polar completion"), ("boundary_hold", "Boundary continuation"),
                          ("fitted_log_distance", "Fitted log-distance"))
    )
    case_rows = []
    for number, case in enumerate(examples, 1):
        panels = []
        for image in case["images"]:
            caption = (f'Case {number}: {case["name"]} | {image["label"]} | '
                       f'Outdoor-annulus RMSE {case["rmse_db"]:.2f} dB. '
                       'Gold ring: known-center boundary. Gray: unscored/missing. '
                       'Maps share -162 to -75 dB encoded-gain colors; absolute error uses 0 to 30 dB.')
            panels.append(
                f'<button class="tile" type="button" data-caption="{escape(caption, quote=True)}" '
                f'aria-label="Enlarge {escape(caption, quote=True)}"><img width="256" height="256" '
                f'src="{image["uri"]}" alt="{escape(caption, quote=True)}"></button>'
            )
        case_rows.append(
            f'<article class="case-row" data-case="{number}"><div class="case-label">'
            f'<span class="percentile">Near percentile {case["requested_percentile"]:.0f}</span>'
            f'<strong>{case["rmse_db"]:.2f}<small> dB RMSE</small></strong>'
            f'<span class="filename">{escape(case["name"])}</span></div>{"".join(panels)}</article>'
        )
    split = result["transfer"]["samples"]
    improvement = 100 * (1 - metric("transfer", "network") / metric("transfer", "boundary_hold"))
    tokens = {
        "@@PARAMETERS@@": f"{parameters:,}", "@@METRIC_ROWS@@": rows,
        "@@IN_SCALE@@": f'{metric("in-scale", "network"):.2f}',
        "@@TRANSFER@@": f'{metric("transfer", "network"):.2f}',
        "@@IMPROVEMENT@@": f"{improvement:.1f}", "@@SAMPLES@@": f"{split:,}",
        "@@EPOCHS@@": str(result["training"]["epochs"]), "@@BEST_EPOCH@@": str(best["epoch"]),
        "@@MINUTES@@": f'{sum(row["epoch_seconds"] for row in history)/60:.0f}',
        "@@VALIDATION_CHART@@": line_chart(history, lambda row: rmse_to_dB(
            row["validation"]["metrics"]["network"]["annulus"]["rmse_normalized"]
        ), "#087f8c", "Validation annulus RMSE (dB)", best["epoch"]),
        "@@TRAIN_CHART@@": line_chart(history, lambda row: row["train_loss"],
                                      "#7868b4", "Training objective (mixed loss, not dB)", best["epoch"]),
        "@@CASES@@": "\n".join(case_rows), "@@CHECKPOINT@@": checkpoint_hash[:16],
        "@@BATCH@@": str(config["training"]["batch_size"]),
        "@@SEED@@": str(config["training"]["seed"]),
        "@@LR@@": f'{config["training"]["learning_rate"]:.0e}',
        "@@TRAIN_IMAGES@@": f'{split_sizes["train"]:,}',
        "@@VAL_IMAGES@@": f'{split_sizes["validation"]:,}',
        "@@CASE_MANIFEST@@": json.dumps([
            {key: value for key, value in case.items() if key != "images"} for case in examples
        ]).replace("<", "\\u003c"),
    }
    template = Path(__file__).with_name("deck_template.html").read_text(encoding="utf-8")
    for token, value in tokens.items():
        template = template.replace(token, value)
    if "@@" in template:
        raise ValueError("Unresolved deck template token")
    return template


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=cli.EXPERIMENT / "artifacts" / "oracle-radial-gru-seed42")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--render-only", action="store_true", help="Rebuild HTML from already-exported examples; no inference")
    args = parser.parse_args(argv)
    run = args.run_dir.resolve()
    result = json.loads((run / "experiment_result.json").read_text(encoding="utf-8"))
    history = json.loads((run / "history.json").read_text(encoding="utf-8"))
    checkpoint_path = run / "best.pt"
    signature = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    if signature != result["transfer"]["checkpoint_sha256"] or signature != result["in-scale"]["checkpoint_sha256"]:
        raise ValueError("Deck checkpoint does not match the published test evaluations")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config, manifest = checkpoint["config"], checkpoint["manifest"]
    if config["data"]["conditioning"] != "oracle":
        raise ValueError("This presentation describes the oracle-conditioned experiment")
    output = run / "presentation"
    if args.render_only:
        metadata = json.loads((output / "examples.json").read_text(encoding="utf-8"))
        if metadata["checkpoint_sha256"] != signature:
            raise ValueError("Saved visual examples belong to a different checkpoint")
        examples = metadata["examples"]
        for number, example in enumerate(examples, 1):
            example["images"] = [{
                "label": label,
                "uri": "data:image/png;base64," + base64.b64encode((
                    output / f"case-{number:02d}-{label.lower().replace(' ', '-')}.png"
                ).read_bytes()).decode("ascii"),
            } for label in PANEL_LABELS]
        model = PolarCompletionNet(**config["model"])
        model.load_state_dict(checkpoint["model"], strict=True)
        html = build_html(config, result, history, examples, sum(p.numel() for p in model.parameters()), signature,
                          {key: len(names) for key, names in manifest["splits"].items()})
        (output / "index.html").write_text(html, encoding="utf-8")
        print(json.dumps({"deck": str(output / "index.html"), "status": "rendered_without_inference"}))
        return
    validate_manifest(manifest, discover_pairs(config["data"]["terrain_dir"], config["data"]["target_dir"]))
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    model = PolarCompletionNet(**config["model"]).to(device).eval()
    model.load_state_dict(checkpoint["model"], strict=True)
    source = cli.dataset(config, manifest, "test", transfer=True)
    records, rmse = score_test_cases(model, source, config, device)
    expected = result["transfer"]["metrics"]["network"]["annulus"]["rmse_normalized"]
    # Half of the displayed 0.01 dB precision; retain the raw GPU re-scoring delta.
    delta_db = rmse_to_dB(rmse) - rmse_to_dB(expected)
    if len(records) != result["transfer"]["samples"] or abs(delta_db) > 0.005:
        raise ValueError(
            f"Visualization scoring mismatch: actual={rmse}, expected={expected}, "
            f"samples={len(records)}, valid_pixels={sum(row['valid_pixels'] for row in records)}"
        )
    output.mkdir(exist_ok=True)
    selected = select_examples(records)
    examples = export_examples(model, source, selected, output, device, config["training"]["batch_size"])
    parameters = sum(parameter.numel() for parameter in model.parameters())
    html = build_html(config, result, history, examples, parameters, signature,
                      {key: len(names) for key, names in manifest["splits"].items()})
    (output / "index.html").write_text(html, encoding="utf-8")
    metadata = {
        "checkpoint_sha256": signature, "pair_sha256": manifest["pair_sha256"],
        "test_names_sha256": hashlib.sha256("\n".join(source.names).encode()).hexdigest(),
        "samples": len(records), "reproduced_transfer_rmse_db": rmse_to_dB(rmse),
        "gpu_rescoring_delta_db": delta_db, "gpu_rescoring_tolerance_db": 0.005,
        "rmse_to_db_multiplier": rmse_to_dB(1.0),
        "selection": "Nearest per-image RMSE ranks at p10/p30/p50/p70/p90, distinct terrain IDs",
        "scoring": "Unclipped predictions; valid outdoor Cartesian annulus only",
        "display": {"encoded_gain_db": [-162, -75], "absolute_error_db": [0, ERROR_LIMIT_DB]},
        "examples": [{key: value for key, value in case.items() if key != "images"} for case in examples],
    }
    cli.write_json(output / "examples.json", metadata)
    cli.write_json(output / "per-image-test-scores.json", records)
    print(json.dumps({"deck": str(output / "index.html"), **metadata}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
