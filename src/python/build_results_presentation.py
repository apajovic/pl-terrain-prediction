"""Build a self-contained, four-slide HTML presentation from measured results."""

import argparse
import base64
from html import escape
import json
import math
from pathlib import Path


MODEL_ORDER = ("radiounet", "pmnet", "mamba", "polar_transformer")
AXIAL_SNAPSHOT = {
    "parameters": 4_090_885,
    "tuning_rmse_db": 1.5090372274620525,
    "global_step": 129250,
    "date": "December 16, 2026",
    "inference_ms_per_image": 26.214688548861885,
    "test": {
        "split_sha256": "be2c35dc2017f5cfb98e7fa8be57b0364eb44ac0ce1d971a5730aa8e5e51a60b",
        "checkpoint_sha256": "ace3a0d2eb86581ab417f5215d7d2d9bd70fa041e47ab6ad96e28cfc3ae2cc55",
        "rmse_db": 1.45363503236124,
        "mae_db": 0.8648208333612174,
        "p95_absolute_error_db": 3.0621225833892822,
        "within_0_5db_percent": 53.10685645701237,
    },
}


def _bottleneck_results_slide():
    bottlenecks = (
        ("Transformer + ASPP, fresh control", 3.587823, 3.541519, 27.2208),
        ("Axial attention", 3.555322, 3.501018, 27.9726),
        ("Large-kernel convolution", 3.680793, 3.640248, 23.7878),
        ("Axial Mamba", 3.541998, 3.492228, 27.4818),
    )
    rows = "".join(
        f'<tr><th scope="row">{escape(name)}</th><td>{tuning:.3f}</td>'
        f'<td>{comparison:.3f}</td><td>{within:.2f}%</td></tr>'
        for name, tuning, comparison, within in bottlenecks
    )
    intuition = (
        ("Transformer + ASPP", "Self-attention connects distant cells while parallel ASPP branches look across different radial and angular scales. The bypass keeps the encoder's original features available for fusion."),
        ("Axial attention", "Rather than attend across all 3,072 cells at once, it passes context along radius and then angle. Local mixing preserves nearby patterns while axial attention carries information farther across the map."),
        ("Large-kernel convolution", "A wide depthwise filter sees a broad neighborhood in one operation. It captures extended local patterns efficiently, but applies the same fixed filter regardless of the input content."),
        ("Axial Mamba", "Selective state-space scans pass information along radial and angular paths in both directions. This gives sequence-like long-range context alongside a local branch and learned fusion."),
    )
    intuition_cards = "".join(
        f'<article class="intuition-card"><b>{escape(title)}</b><p>{escape(text)}</p></article>'
        for title, text in intuition
    )
    return f'''<section class="slide" id="bottleneck-results" aria-labelledby="bottleneck-title">
<div class="eyebrow">04 / 10,000-update context comparison</div>
<h2 id="bottleneck-title">How the bottlenecks compare after 10,000 updates</h2>
<p class="lead">Each context was initialized from scratch and trained for the same 10,000 updates, with the shared encoder and decoder frozen. Selection used 2,024 tuning images; comparison used 6,413 images.</p>
<div class="table-wrap"><table><thead><tr><th scope="col">Bottleneck</th><th scope="col">Tuning RMSE<br>dB</th><th scope="col">Comparison RMSE<br>dB</th><th scope="col">Comparison within<br>±0.5 dB</th></tr></thead><tbody>{rows}</tbody></table></div>
<div class="intuition-grid" aria-label="Intuition for each bottleneck"><h3>What each bottleneck is doing</h3>{intuition_cards}</div>
<p class="note">Axial Mamba has the lowest comparison RMSE; axial attention has the highest ±0.5 dB fraction. Their RMSE difference is only 0.009 dB. Single seed; the frozen backbone was trained with Transformer+ASPP, and historical split leakage means these are descriptive results, not untouched-test generalization.</p>
</section>'''


def image_uri(path):
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode("ascii")


def _metric(value, digits=3):
    return f"{value:.{digits}f}"


def _timing_cell(timing, model_key, field, digits):
    value = timing.get("models", {}).get(model_key, {}).get(field)
    if value is None:
        return "TBD"
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Invalid timing value for {model_key}.{field}")
    return f"{value:.{digits}f}"


def _within_half_db_cell(holdout):
    value = holdout.get("within_0_5db_percent")
    if value is None:
        return "TBD"
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Invalid within_0_5db_percent value")
    return f"{value:.1f}%"


def _architecture_svg(score):
    return """<svg class="architecture-graph" viewBox="0 0 620 570" role="img"
aria-label="Axial-attention polar architecture: four CNN stages with three downsamplings feed four blocks of local mixing, radial then angular attention, and a channel MLP. A skip decoder reconstructs gain, followed by Cartesian reconstruction. Final tuning RMSE @@AXIAL_SCORE@@ dB at update @@AXIAL_STEP@@.">
<defs><marker id="arrow" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0 0L7 3.5L0 7z" fill="#6b8491"/></marker></defs>
<g font-family="system-ui,sans-serif" text-anchor="middle">
<rect class="axial-score-badge" x="454" y="4" width="162" height="66" rx="9" fill="#e5f3ed" stroke="#087f78"/>
<text x="535" y="24" fill="#086b60" font-size="14" font-weight="800">@@AXIAL_SCORE@@ dB RMSE</text>
<text x="535" y="42" fill="#42616b" font-size="11">(final fine-tune)</text>
<text x="535" y="58" fill="#42616b" font-size="11">update @@AXIAL_STEP@@</text>
<rect x="175" y="8" width="270" height="48" rx="9" fill="#eaf3f3" stroke="#b7cdcf"/>
<text x="310" y="28" fill="#173440" font-size="14" font-weight="700">Transmitter-centered polar input</text>
<text x="310" y="46" fill="#42616b" font-size="12">256 × 768 buildings + r / sinθ / cosθ</text>
<rect x="150" y="79" width="320" height="58" rx="9" fill="#eaf3f3" stroke="#b7cdcf"/>
<text x="310" y="101" fill="#173440" font-size="14" font-weight="700">Dilated CNN encoder</text>
<text x="310" y="121" fill="#42616b" font-size="12">40 → 80 → 160 → 240 channels · 3 downsamplings</text>
<rect x="65" y="158" width="490" height="263" rx="12" fill="#f1f6f7" stroke="#a7bdc5" stroke-dasharray="5 3"/>
<text x="310" y="182" fill="#173440" font-size="15" font-weight="700">Axial bottleneck: 32 × 96 cells, 240 channels</text>
<text x="310" y="202" fill="#42616b" font-size="12">Repeat ×4 · residual connections within each sublayer</text>
<rect x="150" y="215" width="320" height="35" rx="7" fill="#dcefeb" stroke="#93beb5"/>
<text x="310" y="237" fill="#173440" font-size="12" font-weight="700">3 × 3 depthwise local mixing</text>
<rect x="150" y="263" width="320" height="35" rx="7" fill="#e4eef8" stroke="#a9bfd5"/>
<text x="310" y="285" fill="#173440" font-size="12" font-weight="700">Radial attention · 32 positions · 4 heads</text>
<rect x="150" y="311" width="320" height="35" rx="7" fill="#e4eef8" stroke="#a9bfd5"/>
<text x="310" y="333" fill="#173440" font-size="12" font-weight="700">Angular attention · 96 positions · 4 heads</text>
<rect x="150" y="359" width="320" height="35" rx="7" fill="#fff" stroke="#b7cdcf"/>
<text x="310" y="381" fill="#173440" font-size="12" font-weight="700">Channel MLP · 240 → 720 → 240</text>
<text x="310" y="411" fill="#42616b" font-size="11">Shape preserved through all four blocks</text>
<rect x="150" y="448" width="320" height="49" rx="9" fill="#eaf3f3" stroke="#b7cdcf"/>
<text x="310" y="469" fill="#173440" font-size="14" font-weight="700">Skip-connected decoder + polar head</text><text x="310" y="487" fill="#42616b" font-size="12">3 upsampling stages → 256 × 768 gain</text>
<rect x="175" y="521" width="270" height="42" rx="9" fill="#dcefeb" stroke="#93beb5"/>
<text x="310" y="539" fill="#173440" font-size="13" font-weight="700">FP32 Cartesian reconstruction</text><text x="310" y="555" fill="#42616b" font-size="12">256 × 256 evaluated gain map</text>
<text x="77" y="463" fill="#627980" font-size="11">3 encoder</text><text x="77" y="479" fill="#627980" font-size="11">skip connections</text>
</g>
<g fill="none" stroke="#6b8491" stroke-width="1.7" marker-end="url(#arrow)">
<path d="M310 56V79"/><path d="M310 137V158"/>
<path d="M310 205V215"/><path d="M310 250V263"/><path d="M310 298V311"/><path d="M310 346V359"/>
<path d="M310 394V400M310 421V448"/><path d="M310 497V521"/>
</g><path d="M150 108H4V473H150" fill="none" stroke="#91aaa9" stroke-width="1.7" stroke-dasharray="5 4" marker-end="url(#arrow)"/>
</svg>""".replace("@@AXIAL_SCORE@@", score)


def _feature_list():
    return """<ol class="features">
<li><strong>Transmitter-centered polar grid</strong><span>Buildings are unwrapped around the transmitter on a 256 × 768 radius–angle grid. <a href="https://arxiv.org/abs/1709.01889" rel="noreferrer">Polar Transformer Networks</a></span></li>
<li><strong>Periodic angular boundaries</strong><span>Circular padding joins angular edges; radial padding replicates instead of wrapping. <a href="https://arxiv.org/abs/2007.10588" rel="noreferrer">Cyclic convolutional networks</a></span></li>
<li><strong>Position-aware attention</strong><span>Normalized radius and sin/cos angle accompany the input. Learned relative biases use signed/absolute radial distance and periodic sin/cos angular differences. <a href="https://arxiv.org/abs/1807.03247" rel="noreferrer">CoordConv</a> inspiration</span></li>
<li><strong>Dilated encoder and local detail</strong><span>Four CNN stages use widths 40/80/160/240 and dilations 1/1/2/4. Each bottleneck block starts with a 3×3 depthwise convolution to retain local spatial detail.</span></li>
<li><strong>Four axial-attention blocks</strong><span>Four-head radial attention connects 32 distance positions along each direction; angular attention then connects 96 directions at each distance. A channel MLP uses 3× expansion. Every sublayer has its own residual connection. <a href="https://arxiv.org/abs/1912.12180" rel="noreferrer">Axial Attention</a> · <a href="https://arxiv.org/abs/2003.07853" rel="noreferrer">Axial-DeepLab</a> inspiration</span></li>
<li><strong>Skip decoding and Cartesian fine-tuning</strong><span>A three-stage decoder reuses encoder skips and predicts polar gain. FP32 reconstruction maps it back to Cartesian space; outdoor-circle Cartesian MSE drives training. <a href="polar-axial-finetune.md">Fine-tuning notes</a></span></li>
</ol>"""


def _read_comparison(directory):
    comparison = json.loads((directory / "comparison.json").read_text(encoding="utf-8"))
    timing_path = directory / "timing.json"
    timing = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.exists() else {}
    return comparison["protocol"], comparison["models"], timing


def _error_cells(metrics):
    return (
        f'<td class="primary">{_metric(metrics["rmse_db"])}</td>'
        f'<td>{_metric(metrics["mae_db"])}</td><td>{_metric(metrics["p95_absolute_error_db"])}</td>'
        f'<td>{_within_half_db_cell(metrics)}</td>'
    )


def _baseline_row(key, model, timing, label, *, highlighted=False, show_full=False):
    inputs = "Buildings + TX" if model["input_channels"] == 2 else "Buildings"
    full_cell = f'<td>{_metric(model["full_validation"]["rmse_db"])}</td>' if show_full else ""
    return (
        f'<tr class="{"best" if highlighted else ""}">'
        f'<th scope="row">{escape(label)}<small>{inputs} &middot; {model["parameters"] / 1e6:.2f}M parameters</small></th>'
        f'<td>{_timing_cell(timing, key, "inference_ms_per_image", 2)}</td>'
        f'<td>{_timing_cell(timing, key, "training_seconds_per_update", 3)}</td>'
        f'{full_cell}{_error_cells(model["comparison_holdout"])}</tr>'
    )


def build(directory):
    directory = Path(directory)
    protocol, models, timing = _read_comparison(directory)
    original_split = protocol.get("evaluation_split") == "original_cartesian_10_percent"
    expected = (5624, 5624) if original_split else (8437, 6413)
    if (protocol["samples"], protocol["holdout_samples"]) != expected:
        raise ValueError("Unexpected report sample counts")
    if set(models) != set(MODEL_ORDER):
        raise ValueError("All four measured models are required")

    best = min(MODEL_ORDER, key=lambda key: models[key]["comparison_holdout"]["rmse_db"])
    best_mae = min(MODEL_ORDER, key=lambda key: models[key]["comparison_holdout"]["mae_db"])
    axial_test = AXIAL_SNAPSHOT["test"] if (
        original_split and protocol.get("validation_split_sha256") == AXIAL_SNAPSHOT["test"]["split_sha256"]
    ) else None
    if axial_test and axial_test["rmse_db"] < models[best]["comparison_holdout"]["rmse_db"]:
        best = "axial_attention"
    if axial_test and axial_test["mae_db"] < models[best_mae]["comparison_holdout"]["mae_db"]:
        best_mae = "axial_attention"
    mamba = models["mamba"]["comparison_holdout"]["rmse_db"]
    polar_model = models["polar_transformer"]
    polar = polar_model["comparison_holdout"]["rmse_db"]
    improvement = (1 - polar / mamba) * 100

    evaluation_name = "Test set" if original_split else "Comparison holdout"
    evaluation_rmse = f"{evaluation_name}<br>RMSE ({protocol['holdout_samples']})"
    columns = [
        '<th scope="col">Model / inputs</th>',
        '<th scope="col">Inference<br>ms / image</th>',
        '<th scope="col">Mean training<br>s / update</th>',
    ]
    if not original_split:
        columns.append(f'<th scope="col">Full validation<br>RMSE ({protocol["samples"]})</th>')
    columns.extend([
        f'<th scope="col">{evaluation_rmse}</th>',
        f'<th scope="col">{evaluation_name}<br>MAE</th>',
        f'<th scope="col">{evaluation_name}<br>P95 abs. error</th>',
        f'<th scope="col">{evaluation_name}<br>Within &plusmn;0.5 dB</th>',
    ])
    table_rows = []
    provenance = []
    for key in MODEL_ORDER:
        model = models[key]
        label = "Transformer + ASPP (reference)" if key == "polar_transformer" else model["label"]
        table_rows.append(_baseline_row(key, model, timing, label, highlighted=key == best, show_full=not original_split))
        provenance.append(
            f'<li><b>{escape(label)}</b><br><code>{escape(model["checkpoint"])}</code>'
            f'<br>SHA-256: <code>{escape(model["checkpoint_sha256"])}</code></li>'
        )

    axial_label = (f'Axial attention <small>Buildings &middot; {AXIAL_SNAPSHOT["parameters"] / 1e6:.2f}M parameters</small>'
                   f'<small>Final checkpoint at update {AXIAL_SNAPSHOT["global_step"]:,}</small>')
    axial_full_cell = '' if original_split else '<td>—</td>'
    axial_rmse = _metric(axial_test["rmse_db"]) if axial_test else "—"
    axial_mae = _metric(axial_test["mae_db"]) if axial_test else "—"
    axial_p95 = _metric(axial_test["p95_absolute_error_db"]) if axial_test else "—"
    axial_within = _within_half_db_cell(axial_test) if axial_test else "—"
    table_rows.append(
        f'<tr class="{"best" if best == "axial_attention" else ""}"><th scope="row">{axial_label}</th>'
        f'<td>{AXIAL_SNAPSHOT["inference_ms_per_image"]:.2f}<small>10k checkpoint</small></td>'
        f'<td>—</td>{axial_full_cell}<td class="primary">{axial_rmse}</td>'
        f'<td>{axial_mae}</td><td>{axial_p95}</td><td>{axial_within}</td></tr>'
    )
    if axial_test:
        provenance.append(
            '<li><b>Axial attention</b><br>Runtime output: '
            '<code>output/polar-axial-final-test-20261216/checkpoint.pt</code>'
            f'<br>SHA-256: <code>{escape(axial_test["checkpoint_sha256"])}</code></li>'
        )
    axial_evaluation_note = (
        f'Axial attention test metrics use the final checkpoint at update {AXIAL_SNAPSHOT["global_step"]:,} '
        f'({AXIAL_SNAPSHOT["date"]}).' if axial_test else
        "Axial attention's matched evaluation for this split is pending."
    )

    image_rows = []
    for rank, sample in enumerate(protocol["image_samples"], 1):
        filename = sample["filename"].replace("_unwrap.png", ".png")
        cards = []
        for key, title, suffix in (
            (None, "Ground truth", "ground-truth"),
            ("mamba", "Legacy Mamba", "mamba"),
            ("polar_transformer", "Transformer + ASPP reference", "polar_transformer"),
        ):
            score = ""
            if key:
                measured = next(row for row in models[key]["image_samples"] if row["rank"] == rank)
                if measured["filename"] != sample["filename"]:
                    raise ValueError("Image triplet identities differ")
                score = f'<span>{_metric(measured["rmse_db"])} dB RMSE</span>'
            cards.append(
                f'<figure><img src="{image_uri(directory / f"sample-{rank}-{suffix}.png")}" '
                f'alt="{escape(title)} gain map for {escape(filename)}" width="256" height="256">'
                f'<figcaption>{escape(title)}{score}</figcaption></figure>'
            )
        image_rows.append(
            f'<div class="triplet"><div class="sample-label">0{rank}<small>{escape(filename)}</small></div>'
            + "".join(cards) + "</div>"
        )

    mask_path = directory / "mask-application.png"
    mask_figure = ""
    if mask_path.exists():
        mask_figure = (
            '<figure class="mask-illustration"><img src="' + image_uri(mask_path) +
            '" alt="Illustration of the evaluation mask: building pixels and pixels outside the outdoor circle are excluded; only valid outdoor pixels inside the circle contribute to the reported metrics." '
            'width="1800" height="435"><figcaption>Evaluation mask: valid outdoor pixels inside the circle contribute to the metrics.</figcaption></figure>'
        )

    timing_protocol = timing.get("protocol", {})
    timing_notes = timing_protocol.get("description")
    if not timing_notes:
        timing_notes = "Timing measurements TBD; training time per optimizer update, not epoch."
    else:
        timing_notes = escape(str(timing_notes))
        timing_notes += " Training time is seconds per optimizer update, not epoch."
    includes_reconstruction = timing_protocol.get("inference_includes_reconstruction")
    mentions_polar_reconstruction = (
        "polar" in timing_notes.lower() and "reconstruction" in timing_notes.lower()
    )
    if isinstance(includes_reconstruction, bool) and not mentions_polar_reconstruction:
        timing_notes += (
            " Polar Transformer inference "
            + ("includes" if includes_reconstruction else "excludes")
            + " FP32 Cartesian reconstruction."
        )
    timing_notes += " Missing timing values are shown as TBD."

    split_details = (
        '<p class="note"><b>Split caveat:</b> the test set reconstructs the seed-42 Cartesian 10% split; it is not an independent Transformer test set. Some evaluated images may have been used to train the Transformer. Augmentation occurred before splitting, and original checkpoint membership is unknown. Treat these as descriptive results, not an uncontaminated generalization ranking.</p>'
        if original_split else
        '<p class="note"><b>Validation caveat:</b> the comparison holdout was not used for fine-tuning checkpoint selection, but it was part of historical model selection. Original train/validation map overlap and legacy checkpoint training membership are unresolved; these are not untouched-test generalization claims.</p>'
    )
    if not original_split:
        split_details = (
            '<p class="note"><b>Historical-split warning:</b> PMNet scores 2.108 dB on the 846 report images overlapping the reconstructed old Cartesian 10% validation split, versus 1.350 dB on the other 7,591. Its aggregate advantage may reflect historical training overlap; it is not evidence that PMNet generalizes best. Checkpoint membership is unknown.</p>'
            + split_details
        )
    mask_note = "Building pixels and pixels outside the circle are excluded from both numerator and denominator."

    return _render_deck(_COMPARISON_SLIDES + _bottleneck_results_slide(), {
        "@@EVALUATION_NAME@@": escape(evaluation_name.lower()),
        "@@POLAR_SCORE@@": _metric(polar),
        "@@IMPROVEMENT@@": f"{improvement:.1f}",
        "@@SAMPLE_COUNT@@": str(protocol["holdout_samples"]),
        "@@MASK_FIGURE@@": mask_figure,
        "@@COLUMNS@@": "".join(columns),
        "@@TABLE@@": "".join(table_rows),
        "@@BEST_RMSE@@": escape("Axial attention" if best == "axial_attention" else
                                "Transformer + ASPP" if best == "polar_transformer"
                                else models[best]["label"]),
        "@@BEST_MAE@@": escape("Axial attention" if best_mae == "axial_attention" else
                                "Transformer + ASPP" if best_mae == "polar_transformer"
                                else models[best_mae]["label"]),
        "@@AXIAL_EVALUATION_NOTE@@": axial_evaluation_note,
        "@@TIMING_NOTES@@": timing_notes,
        "@@SPLIT_DETAILS@@": split_details,
        "@@MASK_NOTE@@": mask_note,
        "@@SPLIT_HASH@@": escape(protocol.get("validation_split_sha256", "not supplied")),
        "@@PROVENANCE@@": "".join(provenance),
        "@@IMAGES@@": "".join(image_rows),
    })


def _render_deck(slides, replacements, extra_css=""):
    body = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Polar axial attention | Path-loss prediction results</title>
<style>
:root{{color-scheme:light;--bg:#f7f8f6;--panel:#fff;--ink:#19313b;--muted:#526a74;--accent:#087f78;--line:#d5e0e1;--soft:#eaf3f3}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}}
main{{max-width:1440px;margin:auto;padding:30px 56px 86px}}.slide{{min-height:calc(100vh - 116px);padding-top:8px}}
.js .slide:not(.active){{display:none}}.eyebrow{{font-size:12px;text-transform:uppercase;letter-spacing:.16em;color:var(--accent);font-weight:750}}
h1{{font-size:clamp(32px,4vw,54px);line-height:1.08;letter-spacing:-.035em;margin:10px 0 12px;max-width:1100px}}
h2{{font-size:clamp(29px,3.2vw,43px);line-height:1.12;letter-spacing:-.03em;margin:10px 0 14px}}
p{{margin:9px 0}}.lead{{font-size:18px;color:var(--muted);max-width:1050px}}.accent{{color:var(--accent)}}
.chips{{display:flex;flex-wrap:wrap;gap:9px;margin:15px 0}}.chip{{padding:7px 12px;border:1px solid var(--line);border-radius:8px;background:var(--panel);color:var(--muted);font-size:14px}}.chip b{{color:var(--ink)}}
.method-layout{{display:grid;grid-template-columns:0.85fr 1.15fr;gap:28px;align-items:start;margin:14px 0}}
.architecture-graph{{display:block;width:100%;height:auto;max-height:500px;margin:0;background:#fff;border:1px solid var(--line);border-radius:10px}}
.features{{display:grid;grid-template-columns:1fr;gap:15px;padding-left:22px;margin:0}}.features li{{padding-left:4px;color:var(--muted);font-size:13px}}.features strong{{display:block;color:var(--ink);font-size:14px}}.features span{{display:block}}a{{color:#086c72;text-decoration-thickness:1px;text-underline-offset:2px}}a:focus-visible{{outline:2px solid var(--accent);outline-offset:2px}}
.note{{font-size:11px;color:var(--muted);border-top:1px solid var(--line);padding-top:8px;margin-top:10px}}
.training-notes{{font-size:11px;color:var(--muted);background:#eef3f2;border-radius:8px;padding:8px 12px;margin:10px 0}}.training-notes p{{margin:3px 0}}
.result-banner{{display:flex;gap:24px;align-items:center;background:var(--soft);border:1px solid var(--line);border-radius:12px;padding:12px 18px;margin:15px 0}}
.big{{font-size:38px;font-weight:760;color:var(--accent);line-height:1.2;white-space:nowrap}}.result-banner p{{color:var(--muted);margin:0}}
.status-estimate{{font-size:12px;max-width:285px;margin-top:3px;color:var(--muted)}}
.table-wrap{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;margin:12px 0;background:var(--panel)}}
.intuition-grid{{display:grid;grid-template-columns:repeat(2,1fr);gap:8px 14px;margin:8px 0}}.intuition-grid h3{{grid-column:1/-1;font-size:16px;margin:4px 0 0}}.intuition-card{{border-left:3px solid var(--accent);padding:5px 10px;background:#fff;border-radius:0 6px 6px 0;font-size:11px;color:var(--muted)}}.intuition-card b{{color:var(--ink)}}.intuition-card p{{margin:3px 0}}
th,td{{text-align:right;padding:10px 9px;border-bottom:1px solid var(--line);white-space:nowrap}}thead th{{font-size:11px;color:var(--muted);font-weight:650}}
th:first-child{{text-align:left}}tbody th{{font-weight:650}}small{{display:block;font-size:10px;color:var(--muted);font-weight:400;white-space:normal}}
.best{{background:#e5f3ed}}.best .primary{{color:#086b60;font-weight:800}}.primary{{font-weight:750}}
.cautions{{display:grid;grid-template-columns:1fr 1fr;gap:12px;font-size:11px;color:var(--muted)}}.cautions p{{margin:0}}
details{{font-size:10px;color:var(--muted);margin-top:8px}}summary{{cursor:pointer;color:var(--accent)}}code{{overflow-wrap:anywhere;font-size:10px}}
.mask-illustration{{max-width:900px;margin:8px auto 4px;text-align:center}}.mask-illustration img{{display:block;width:100%;height:auto;max-height:150px;object-fit:contain;background:#fff;border:1px solid var(--line);border-radius:7px}}.mask-illustration figcaption{{font-size:10px;color:var(--muted);margin-top:3px}}
.triplet{{display:grid;grid-template-columns:142px repeat(3,minmax(0,1fr));gap:16px;align-items:center;margin:12px auto;max-width:1030px}}
.sample-label{{color:var(--accent);font-size:20px;font-weight:750}}.sample-label small{{overflow-wrap:anywhere;margin-top:5px;max-width:140px}}
figure{{margin:0;max-width:240px}}.triplet img{{display:block;width:100%;height:auto;max-height:180px;object-fit:contain;background:#fff;border:1px solid var(--line);border-radius:7px}}
.triplet figcaption{{display:flex;justify-content:space-between;gap:5px;font-size:10px;margin-top:4px;color:var(--muted)}}.triplet figcaption span{{color:var(--accent);white-space:nowrap}}
.legend{{display:flex;flex-wrap:wrap;align-items:center;gap:11px;font-size:10px;color:var(--muted);margin:8px auto;max-width:1030px}}.gradient{{height:9px;width:170px;background:linear-gradient(90deg,#440154,#414487,#2a788e,#22a884,#7ad151,#fde725);border-radius:3px}}
.swatch{{display:inline-block;width:10px;height:10px;vertical-align:middle;background:#64748b;border:1px solid var(--line);margin-right:5px}}
nav{{position:fixed;bottom:0;left:0;right:0;background:#f7f8f6f5;border-top:1px solid var(--line);padding:10px 24px;display:none;align-items:center;justify-content:space-between;gap:16px;backdrop-filter:blur(8px)}}
.js nav{{display:flex}}.nav-title{{font-size:11px;color:var(--muted)}}.controls{{display:flex;align-items:center;gap:12px}}button{{background:var(--panel);border:1px solid var(--line);color:var(--ink);border-radius:6px;padding:7px 12px;cursor:pointer}}
button:disabled{{opacity:.4;cursor:default}}button:focus-visible,summary:focus-visible{{outline:2px solid var(--accent);outline-offset:3px}}.counter{{font-size:11px;color:var(--muted);min-width:40px;text-align:center}}
@media(max-width:850px){{main{{padding:22px 18px 82px}}.features,.cautions{{grid-template-columns:1fr}}.triplet{{grid-template-columns:repeat(3,minmax(0,1fr));gap:7px}}.sample-label{{grid-column:1/-1;font-size:15px}}.sample-label small{{display:inline;margin-left:9px;max-width:none}}.triplet figcaption{{display:block;font-size:9px}}.triplet figcaption span{{display:block}}.nav-title{{display:none}}th,td{{padding:8px 7px}}.architecture-graph{{max-height:none}}.result-banner{{align-items:flex-start;gap:12px}}}}
@media(max-width:850px){{.intuition-grid{{grid-template-columns:1fr}}.intuition-grid h3{{grid-column:auto}}}}
@media print{{@page{{size:A4 landscape;margin:10mm}}body{{background:#fff;color:#19313b;font-size:10px;print-color-adjust:exact;-webkit-print-color-adjust:exact}}main{{padding:0;max-width:none}}.js .slide:not(.active),.slide{{display:block!important;break-after:page;min-height:0;padding:0}}.slide:last-child{{break-after:auto}}nav{{display:none!important}}h1{{font-size:30px}}h2{{font-size:27px}}.lead{{font-size:12px}}.features{{gap:6px 20px;margin:8px 0}}.features li{{font-size:10px}}.features strong{{font-size:11px}}.architecture-graph{{max-height:125px;margin:5px 0}}.training-notes{{font-size:9px;padding:5px 8px}}.note,.cautions{{font-size:9px}}.chips{{margin:7px 0}}.chip{{padding:4px 8px}}.result-banner{{padding:8px 12px;margin:8px 0}}.big{{font-size:30px}}th,td{{padding:7px 6px}}.mask-illustration{{max-width:600px;margin:4px auto}}.mask-illustration img{{max-height:82px}}.triplet img{{max-height:125px}}.triplet{{margin:5px auto;max-width:900px}}details{{display:none}}}}
@media(max-width:850px){{.method-layout{{grid-template-columns:1fr}}.architecture-graph{{max-height:none}}}}
@media print{{.method-layout{{grid-template-columns:0.85fr 1.15fr;gap:18px;margin:5px 0}}.architecture-graph{{max-height:300px;margin:0}}.features{{gap:9px;margin:0}}}}
@@EXTRA_CSS@@</style>
</head>
<body>
<main>
<section class="slide active" id="architecture" aria-labelledby="architecture-title">
<div class="eyebrow">01 / Method · Path-loss terrain prediction</div>
<h1 id="architecture-title">How axial attention represents the polar environment</h1>
<p class="lead">A transmitter-centered polar view combines local convolutional detail with radial and angular attention, then reconstructs a Cartesian radio-gain map. Final tuning RMSE: <strong class="accent">@@AXIAL_SCORE@@ dB</strong> at update @@AXIAL_STEP@@.</p>
<div class="chips"><div class="chip"><b>@@PARAMETERS@@M</b> parameters</div><div class="chip"><b>256 × 768</b> polar grid</div><div class="chip"><b>4 blocks / 4 heads</b> axial attention</div><div class="chip"><b>256 × 256</b> Cartesian output</div></div>
<div class="method-layout"><div>@@FEATURES@@</div><div>@@ARCHITECTURE@@<p class="note"><b>Inside axial attention:</b> keep the 32 × 96 grid instead of attending over all 3,072 cells at once. Radial attention runs on 96 sequences of length 32; angular attention runs on 32 sequences of length 96. This factorization connects distance and direction in sequence, with local mixing and a 3× channel MLP in each block.</p></div></div>
<p class="note">Paper citations indicate research inspiration and adaptation; they do not imply an exact reproduction of the published architectures.</p>
<div class="training-notes"><p><b>Training:</b> bottleneck adaptation, then decoder/head adaptation, then completed full-network fine-tuning. AdamW uses separate base LRs: context 1e-4, decoder/head 3e-5, encoder 2e-6; weight decay 5e-5, effective batch 32 (2 × 16), FP16 model, FP32 reconstruction/loss, gradient clipping at 1.</p><p><b>Selection and continuation:</b> outdoor-circle Cartesian MSE; 2,024 tuning images checked every 250 updates. Learning rates halve after four non-improving checks. Training continues beyond stage budgets until eight non-improving checks in a stage started at the largest-group LR floor of 1e-6. Strict resume restores checkpoint, optimizer, and RNG state.</p></div>
</section>
@@SLIDES@@
</main>
<nav aria-label="Slide navigation"><span class="nav-title">POLAR AXIAL ATTENTION / RESULTS · Use arrow keys · Print for PDF</span><div class="controls"><button id="previous" type="button" aria-label="Previous slide">Previous</button><span id="counter" class="counter" aria-live="polite">1 / 4</span><button id="next" type="button" aria-label="Next slide">Next</button></div></nav>
<script>
document.documentElement.classList.add('js');
const slides=Array.from(document.querySelectorAll('.slide'));
const previous=document.getElementById('previous'), next=document.getElementById('next'), counter=document.getElementById('counter');
let current=0;
function show(index){current=Math.max(0,Math.min(slides.length-1,index));slides.forEach((slide,i)=>{slide.classList.toggle('active',i===current);slide.setAttribute('aria-hidden',String(i!==current));});previous.disabled=current===0;next.disabled=current===slides.length-1;counter.textContent=(current+1)+' / '+slides.length;history.replaceState(null,'','#'+slides[current].id);window.scrollTo(0,0);}
previous.addEventListener('click',()=>show(current-1));next.addEventListener('click',()=>show(current+1));
document.addEventListener('keydown',event=>{if(event.target.closest('button,summary,input,textarea,select'))return;if(event.key==='ArrowRight'||event.key==='PageDown'){event.preventDefault();show(current+1);}if(event.key==='ArrowLeft'||event.key==='PageUp'){event.preventDefault();show(current-1);}if(event.key==='Home')show(0);if(event.key==='End')show(slides.length-1);});
const initial=slides.findIndex(slide=>'#'+slide.id===location.hash);show(initial<0?0:initial);
</script>
</body>
</html>
"""
    head, style_start, remainder = body.partition("<style>")
    css, style_end, tail = remainder.partition("</style>")
    body = head + style_start + css.replace("{{", "{").replace("}}", "}") + style_end + tail
    tokens = {
        "@@SLIDES@@": slides,
        "@@EXTRA_CSS@@": extra_css,
        "@@PARAMETERS@@": f"{AXIAL_SNAPSHOT['parameters'] / 1e6:.2f}",
        "@@ARCHITECTURE@@": _architecture_svg(_metric(AXIAL_SNAPSHOT["tuning_rmse_db"])),
        "@@FEATURES@@": _feature_list(),
        "@@AXIAL_SCORE@@": _metric(AXIAL_SNAPSHOT["tuning_rmse_db"]),
        "@@AXIAL_STEP@@": f"{AXIAL_SNAPSHOT['global_step']:,}",
        **replacements,
    }
    for token, value in tokens.items():
        body = body.replace(token, value)
    if "@@" in body:
        raise ValueError("Unresolved presentation token")
    return body


_COMPARISON_SLIDES = """<section class="slide" id="comparison" aria-labelledby="comparison-title">
<div class="eyebrow">02 / Measured checkpoint evaluation</div>
<h2 id="comparison-title">Model comparison results</h2>
<p class="lead">The completed checkpoints were scored on the same image identities and valid outdoor pixels. The final axial-attention checkpoint is included in the table; errors are pooled over valid pixels before RMSE is calculated.</p>
@@MASK_FIGURE@@
<div class="table-wrap"><table><thead><tr>@@COLUMNS@@</tr></thead><tbody>@@TABLE@@</tbody></table></div>
<p><strong class="accent">Lowest RMSE: @@BEST_RMSE@@.</strong> Lowest MAE: @@BEST_MAE@@. Error metrics are in dB; lower is better.</p>
<p class="note">Transformer + ASPP reference: @@POLAR_SCORE@@ dB on @@SAMPLE_COUNT@@ matched @@EVALUATION_NAME@@ images; @@IMPROVEMENT@@% lower RMSE than legacy Mamba. The baseline evaluations date from November 5, 2026. @@AXIAL_EVALUATION_NOTE@@</p>
<p class="note"><b>Timing:</b> @@TIMING_NOTES@@ Axial attention was timed separately on the earlier 10,000-update checkpoint of the same architecture: batch 2, 20 measured passes after five warm-ups, FP16 model plus FP32 reconstruction, with data loading and transfers excluded.</p>
@@SPLIT_DETAILS@@
<div class="cautions"><p><b>Metric:</b> normalized-gain scale ×87. @@MASK_NOTE@@ Green highlights the lowest evaluated-set RMSE.</p><p><b>Checkpoint comparability:</b> PMNet receives buildings + TX position via the repository's centered-v3 adapter; its original baseline config references v4. RadioUNet uses configured firstU output. These local checkpoints are not reproductions of published benchmarks.</p></div>
<details><summary>Reproducibility: checkpoint identities and split</summary><p>Validation split SHA-256: <code>@@SPLIT_HASH@@</code></p><ul>@@PROVENANCE@@</ul><p>Model inference: FP16 AMP. Reconstruction and errors: float32. Pooled accumulation: float64. No prediction clipping or per-image normalization for metrics.</p></details>
</section>
<section class="slide" id="examples" aria-labelledby="examples-title">
<div class="eyebrow">03 / Same scenes, same scale</div>
<h2 id="examples-title">Predicted radio maps for three example scenes</h2>
<p class="lead">Three preselected @@EVALUATION_NAME@@ scenes from distinct source maps. Predictions use the Transformer + ASPP reference, not the axial-attention model. Captions show outdoor-circle RMSE.</p>
@@IMAGES@@
<div class="legend"><span>Normalized gain</span><span>0</span><div class="gradient" aria-label="Fixed normalized gain color scale from zero to one"></div><span>1</span><span><i class="swatch"></i>Buildings (excluded)</span><span>Dark exterior = outside circle (excluded)</span></div>
<p class="note">Samples are the first three evaluated images in reference order with distinct source-map prefixes, selected before inspecting predictions. All nine maps share a fixed [0,1] display scale; display clipping never affects metric computation. Ground truth is the visual baseline.</p>
</section>
"""


_SCENE_CSS = """
.scene-gallery{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin:6px 0}
.scene-heading{font-size:15px;margin:11px 0 0}.scene-card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:8px;break-inside:avoid}
.scene-card header{display:flex;flex-wrap:wrap;justify-content:space-between;gap:3px 8px;font-size:12px;margin-bottom:5px}
.scene-card strong{color:var(--accent);white-space:nowrap}.scene-card.high-error strong{color:#8c4020}
.scene-maps{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:5px}
.scene-maps img{display:block;width:100%;height:auto;border-radius:4px}.scene-maps figcaption{font-size:10px;color:var(--muted);margin-top:3px}
.scene-legend{max-width:none;gap:6px}.scene-legend .gradient{width:75px}
@media(max-width:850px){.scene-gallery{grid-template-columns:1fr}}
@media print{.scene-gallery{grid-template-columns:repeat(3,minmax(0,1fr))}.scene-maps img{max-height:105px;object-fit:contain}}
"""


def build_axial_deck(directory, examples_dir):
    examples_dir = Path(examples_dir)
    data = json.loads((examples_dir / "examples.json").read_text(encoding="utf-8"))
    test = data["test"]
    if (test["global_step"] != AXIAL_SNAPSHOT["global_step"]
            or any(test[key] != AXIAL_SNAPSHOT["test"][key] for key in ("checkpoint_sha256", "split_sha256"))):
        raise ValueError("Gallery must match the final axial test checkpoint and split")
    scenes = data["examples"]
    groups = ("preselected", "high_error")
    if (len(scenes) != 6 or [scene["rank"] for scene in scenes] != list(range(1, 7))
            or [scene["group"] for scene in scenes] != [groups[0]] * 3 + [groups[1]] * 3
            or len({scene["source_map"] for scene in scenes}) != 6):
        raise ValueError("Expected three preselected and three high-error scenes from distinct source maps")
    protocol, models, baseline_timing = _read_comparison(Path(directory))
    baseline_keys = tuple(key for key in MODEL_ORDER if key != "polar_transformer")
    if (protocol.get("evaluation_split") != "original_cartesian_10_percent"
            or protocol["samples"] != test["samples"] or protocol["holdout_samples"] != test["samples"]
            or protocol["validation_split_sha256"] != test["split_sha256"]
            or any(models[key]["validation_split_sha256"] != test["split_sha256"] for key in baseline_keys)):
        raise ValueError("Baseline and axial test evaluations must use the same test split")
    baseline_rows = "".join(
        _baseline_row(key, models[key], baseline_timing, models[key]["label"]) for key in baseline_keys
    )
    galleries = []
    for group, heading in zip(groups, ("Preselected test scenes", "Where the model has its highest errors"), strict=True):
        cards = []
        for scene in (row for row in scenes if row["group"] == group):
            rank = scene["rank"]
            filename = escape(scene["filename"].replace("_unwrap.png", ".png"))
            maps = []
            for suffix, title in (
                ("ground-truth", "Ground truth"),
                ("axial-attention", "Axial prediction"),
                ("absolute-error", "Absolute error"),
            ):
                uri = image_uri(examples_dir / f"sample-{rank}-{suffix}.png")
                maps.append(
                    f'<figure><img src="{uri}" alt="{title} for {filename}" width="256" height="256">'
                    f"<figcaption>{title}</figcaption></figure>"
                )
            card_class = "scene-card high-error" if group == "high_error" else "scene-card"
            cards.append(
                f'<article class="{card_class}"><header><span>{filename}</span>'
                f'<strong>{_metric(scene["rmse_db"], 2)} dB RMSE</strong></header>'
                f'<div class="scene-maps">{"".join(maps)}</div></article>'
            )
        galleries.append(f'<h3 class="scene-heading">{heading}</h3><div class="scene-gallery">{"".join(cards)}</div>')

    timing = data["timing"]
    inference = _metric(timing["mean_batch_seconds"] * 1000 / timing["batch_size"], 2)
    slides = f"""<section class="slide" id="test-results" aria-labelledby="test-title">
<div class="eyebrow">02 / Final checkpoint evaluation</div>
<h2 id="test-title">Axial attention scores {_metric(test["rmse_db"])} dB on the reconstructed test split</h2>
<p class="lead">All four models were scored on the same {test["samples"]:,} images. Errors are pooled over outdoor pixels inside the circle; building pixels and areas outside the circle are excluded.</p>
<div class="table-wrap"><table><thead><tr><th scope="col">Model / inputs</th><th scope="col">Inference<br>ms / image</th><th scope="col">Mean training<br>s / update</th><th scope="col">Test RMSE<br>dB</th><th scope="col">Test MAE<br>dB</th><th scope="col">P95 absolute error<br>dB</th><th scope="col">Within &plusmn;0.5 dB</th></tr></thead>
<tbody>{baseline_rows}<tr class="best"><th scope="row">Axial attention<small>Buildings &middot; {AXIAL_SNAPSHOT["parameters"] / 1e6:.2f}M parameters</small><small>Final checkpoint at update {test["global_step"]:,}</small></th><td>{inference}</td><td>—</td>{_error_cells(test)}</tr></tbody></table></div>
<p class="note"><b>Timing:</b> RTX 3090; inference excludes data loading and transfers. Baselines used model-specific batch sizes. Axial attention was timed at batch {timing["batch_size"]}, including FP32 Cartesian reconstruction. Baseline training times are from a controlled optimizer-step benchmark; no matched training benchmark is available for axial attention.</p>
<p class="note"><b>Split caveat:</b> The seed-42 Cartesian 10% split was reconstructed after augmentation and has historical training and checkpoint-selection overlap. These scores do not establish generalization to unseen source maps.</p>
<details><summary>Reproducibility: checkpoint and split</summary><p>Checkpoint <code>{escape(test["stage"])}</code>, SHA-256 <code>{escape(test["checkpoint_sha256"])}</code>; split SHA-256 <code>{escape(test["split_sha256"])}</code>; {test["valid_pixels"]:,} valid pixels. No prediction clipping for metrics.</p></details>
</section>
<section class="slide" id="examples" aria-labelledby="examples-title">
<div class="eyebrow">03 / Same scenes, same scale</div>
<h2 id="examples-title">Where axial attention matches the radio maps—and where it misses</h2>
<p class="lead">Six test scenes show ground truth, the final axial prediction, and absolute pixel error. Each caption reports outdoor-circle RMSE for that scene.</p>
{"".join(galleries)}
<div class="legend scene-legend"><span>Normalized gain</span><span>0</span><div class="gradient" aria-hidden="true"></div><span>1</span><span>&middot; Absolute error</span><span>0 dB</span><div class="gradient" aria-hidden="true"></div><span>10+ dB</span><span>&middot; <i class="swatch"></i>Buildings excluded; dark exterior outside circle</span></div>
<p class="note">The first three scenes were preselected before inference. The other three have the highest scene RMSE in descending order, skipping source maps already shown. Display clipping does not affect scores.</p>
</section>
"""
    return _render_deck(slides + _bottleneck_results_slide(), {}, _SCENE_CSS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--axial-examples-dir", help="Build the axial-focused deck using these rendered examples")
    args = parser.parse_args()
    destination = Path(args.output)
    html = (build_axial_deck(args.results_dir, args.axial_examples_dir)
            if args.axial_examples_dir else build(args.results_dir))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(html, encoding="utf-8")
    print(destination)
