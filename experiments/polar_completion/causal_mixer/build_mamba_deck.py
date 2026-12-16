"""Build a self-contained, Mamba-only deck from the selected causal checkpoint."""

import base64
import hashlib
from html import escape
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

from .. import cli
from ..build_deck import ERROR_COLORS, GAIN_COLORS, colorize, select_examples, terrain_for_case
from ..data import scene_group
from ..pathloss_rollout.data import RolloutDataset
from .model import CausalBandNet


EXPERIMENT = Path(__file__).resolve().parent.parent
RUN = EXPERIMENT / "artifacts" / "causal-mixer-v2-mamba-seed42"
SUITE = EXPERIMENT / "artifacts" / "causal-mixer-v2-suite-seed42"
OUTPUT = EXPERIMENT / "presentation"
EXAMPLES = EXPERIMENT / "artifacts" / "causal-mamba-examples"
LABELS = ("Terrain", "Ground truth", "Causal Mamba", "Absolute error", "Signed error")


def render_panels(terrain, valid, target, prediction, score_mask, geometry):
    side = terrain.shape[-1]
    yy, xx = np.mgrid[:side, :side]
    center = side // 2
    radius = np.hypot(yy - center, xx - center)
    disk = (radius < geometry.radius) & (valid > 0)
    buildings = (terrain > 0) & disk
    background = np.full((side, side, 3), [233, 238, 243], dtype=np.uint8)
    terrain_rgb = np.full_like(background, [247, 249, 251])
    terrain_rgb[buildings] = [32, 44, 61]
    terrain_rgb[~disk] = background[~disk]
    gain = colorize(target, GAIN_COLORS)
    estimate = colorize(prediction, GAIN_COLORS)
    gain[~disk] = background[~disk]
    estimate[~disk] = background[~disk]
    gain[buildings] = [32, 44, 61]
    estimate[buildings] = [32, 44, 61]

    error_db = prediction - target
    absolute = background.copy()
    absolute[score_mask] = colorize(np.abs(error_db) * 87 / 30, ERROR_COLORS)[score_mask]
    signed = background.copy()
    strength = np.clip(error_db * 87 / 15, -1, 1)
    cool = np.array([49, 105, 173], dtype=np.float32)
    neutral = np.array([250, 250, 248], dtype=np.float32)
    warm = np.array([196, 58, 45], dtype=np.float32)
    positive = strength >= 0
    signed[score_mask & positive] = (
        neutral + strength[..., None] * (warm - neutral)
    )[score_mask & positive].round().astype(np.uint8)
    signed[score_mask & ~positive] = (
        neutral + (-strength[..., None]) * (cool - neutral)
    )[score_mask & ~positive].round().astype(np.uint8)
    for panel in (absolute, signed):
        panel[buildings] = [32, 44, 61]

    panels = {"Terrain": terrain_rgb, "Ground truth": gain,
              "Causal Mamba": estimate, "Absolute error": absolute, "Signed error": signed}
    images = {}
    for label, rgb in panels.items():
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        for ring, color in ((64, "#ffd166"), (128, "#35495e")):
            bounds = (center - ring, center - ring, center + ring, center + ring)
            draw.ellipse(bounds, outline=color, width=2)
        images[label] = image
    return images


def _panel_data_uri(image):
    stream = io.BytesIO()
    image.save(stream, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


@torch.inference_mode()
def gather_records(model, source, config):
    loader = DataLoader(source, batch_size=4, shuffle=False,
                        num_workers=config["training"]["num_workers"], pin_memory=True)
    radius = source.geometry.cart_radius.to("cuda")[None]
    records = []
    for batch in loader:
        batch = cli.to_device(batch, "cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            polar = model(batch["inputs"])
        prediction = source.geometry.to_cartesian(polar.float())
        error = prediction - batch["cart_target"]
        mask = batch["cart_mask"] * (radius >= 64) * (radius < 128)
        sums = (error.square() * mask).sum((1, 2, 3), dtype=torch.float64).cpu().tolist()
        counts = mask.sum((1, 2, 3)).cpu().tolist()
        for name, squared, count in zip(batch["name"], sums, counts):
            if count <= 0:
                raise ValueError(f"No beyond-extent outdoor pixels for {name}")
            records.append({"name": name, "valid_pixels": int(count),
                            "rmse_db": float(np.sqrt(squared / count) * 87),
                            "terrain_group": scene_group(name)})
    return records


@torch.inference_mode()
def export_examples(model, source, selected, batch_config):
    index_by_name = {name: index for index, name in enumerate(source.names)}
    rows = []
    for number, record in enumerate(selected, 1):
        index = index_by_name[record["name"]]
        sample = source[index]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            polar = model(sample["inputs"][None].cuda())
        prediction = source.geometry.to_cartesian(polar.float())[0, 0].cpu().numpy()
        target = sample["cart_target"][0].numpy()
        terrain, valid = terrain_for_case(source, record["name"])
        yy, xx = np.mgrid[:source.geometry.side, :source.geometry.side]
        radius = np.hypot(yy - source.geometry.side // 2, xx - source.geometry.side // 2)
        score_mask = (sample["cart_mask"][0].numpy() > 0) & (radius >= 64) & (radius < 128)
        actual = float(np.sqrt(np.mean((prediction[score_mask] - target[score_mask]).astype(np.float64) ** 2)) * 87)
        if not np.isclose(actual, record["rmse_db"], rtol=1e-4, atol=0.005):
            raise ValueError(f"Exported example score changed for {record['name']}")
        panels = render_panels(terrain[0].numpy(), valid[0].numpy(), target, prediction,
                               score_mask, source.geometry)
        files = {}
        EXAMPLES.mkdir(parents=True, exist_ok=True)
        for label, image in panels.items():
            filename = f"case-{number:02d}-{label.lower().replace(' ', '-')}.png"
            image.save(EXAMPLES / filename)
            files[label] = {"file": filename, "uri": _panel_data_uri(image)}
        rows.append({**record, "rmse_db": actual, "panels": files})
    return rows


def build_html(examples, metrics, checkpoint_sha, split_sha):
    original = (EXPERIMENT / "presentation" / "index.html")
    if original.exists():
        previous = original.read_text(encoding="utf-8")
    else:
        previous = (EXPERIMENT / "artifacts" / "oracle-radial-gru-seed42" /
                    "presentation" / "index.html").read_text(encoding="utf-8")
    import re
    style = re.search(r"<style>(.*?)</style>", previous, re.S)
    if not style:
        raise ValueError("Could not load the existing deck's self-contained styles")
    css = style.group(1) + """
.mamba-cases{margin-top:8px}.mamba-head,.mamba-row{display:grid;grid-template-columns:215px repeat(5,1fr);gap:10px;align-items:center}.mamba-head{height:38px;text-align:center;font-size:17px;font-weight:650}.mamba-head span:first-child{text-align:left}.mamba-row{height:132px;border-top:1px solid #dbe4ec}.mamba-label{display:flex;flex-direction:column;gap:5px}.mamba-label strong{font-size:25px}.mamba-label small{font-size:14px;color:#607487;overflow-wrap:anywhere}.mamba-row img{width:116px;height:116px;justify-self:center;object-fit:cover;border-radius:4px;box-shadow:0 0 0 1px #dce3eb}.mamba-legend{display:grid;grid-template-columns:1fr 1fr 1fr;gap:22px;border-top:1px solid #dbe4ec;padding-top:10px;font-size:14px;color:#607487}.mamba-bar{height:10px;border-radius:4px;margin:5px 0}.mamba-absolute{background:linear-gradient(90deg,#fff7ec,#fee8c8,#fdbb84,#e34a33,#7f0000)}.mamba-signed{background:linear-gradient(90deg,#3169ad,#fafaf8,#c43a2d)}.mamba-rows{display:grid;grid-template-columns:1fr 1fr;gap:22px}.mamba-rows .card{padding:21px 24px}.mamba-rows table{font-size:18px}.mamba-rows th,.mamba-rows td{padding:10px 8px}
"""
    slide1 = """<section class="slide active" id="slide-1"><p class="kicker">01 / Causal radial Mamba</p>
<h1>A local polar encoder feeds a causal Mamba state outward, one radial band at a time</h1>
<p class="subtitle">Terrain is available across the full crop; the signal is predicted. Each Mamba step sees the current and preceding bands, never future signal targets.</p>
<div class="architecture"><div class="card"><svg class="network-diagram" viewBox="0 0 870 500" role="img" aria-label="Five polar terrain and geometry channels enter a local encoder with a 12-row halo. A causal radial Mamba updates one state per 8-row band, a circular angular mixer shares information around each ring, and a halo decoder predicts that band.">
<defs><marker id="m-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0L8 4L0 8z" fill="#728a9d"/></marker></defs><g font-family="Segoe UI,Arial,sans-serif" text-anchor="middle">
<rect x="18" y="24" width="230" height="88" rx="12" fill="#e9f4f3" stroke="#b4d7d2"/><text x="133" y="58" font-size="21" font-weight="650" fill="#193449">Five polar channels</text><text x="133" y="86" font-size="16" fill="#607487">terrain, support, radius, sin/cos θ</text>
<rect x="320" y="24" width="230" height="88" rx="12" fill="#eaf0f9" stroke="#c2d2e8"/><text x="435" y="58" font-size="21" font-weight="650" fill="#193449">Local polar encoder</text><text x="435" y="86" font-size="16" fill="#607487">8-row core + 12-row halo</text>
<rect x="622" y="24" width="230" height="88" rx="12" fill="#e9f4f3" stroke="#b4d7d2"/><text x="737" y="58" font-size="21" font-weight="650" fill="#193449">Causal radial Mamba</text><text x="737" y="86" font-size="16" fill="#607487">one compact state per band</text>
<rect x="320" y="186" width="230" height="88" rx="12" fill="#eaf0f9" stroke="#c2d2e8"/><text x="435" y="220" font-size="21" font-weight="650" fill="#193449">Halo decoder</text><text x="435" y="248" font-size="16" fill="#607487">decode context, crop the core</text>
<rect x="18" y="186" width="230" height="88" rx="12" fill="#fff4de" stroke="#e9c985"/><text x="133" y="220" font-size="21" font-weight="650" fill="#193449">Predict next band</text><text x="133" y="248" font-size="16" fill="#607487">repeat outward; no signal input</text>
<rect x="621" y="151" width="232" height="154" rx="12" fill="#f2f7f9" stroke="#cfdee8"/><text x="737" y="177" font-size="17" font-weight="650" fill="#193449">Circular angular mixing</text><path d="M655 208H805M655 235H805M655 262H805" stroke="#087f8c" stroke-width="6" fill="none" marker-end="url(#m-arrow)"/>
<rect x="18" y="342" width="834" height="132" rx="12" fill="#f5f8fb" stroke="#d5e1ea"/><text x="435" y="376" font-size="21" font-weight="650" fill="#193449">Train on the inner radius; evaluate the same Mamba beyond it</text><text x="435" y="410" font-size="19" fill="#087f8c">Training labels: r &lt; 64 · 8-row autoregressive bands</text><text x="435" y="444" font-size="19" fill="#9d6a11">Evaluation: r &lt; 128 · beyond-extent annulus: 64 ≤ r &lt; 128</text>
</g><g fill="none" stroke="#728a9d" stroke-width="2" marker-end="url(#m-arrow)"><path d="M248 68H313"/><path d="M550 68H615"/><path d="M737 112V127H585V230H557"/><path d="M320 230H255"/></g></svg>
<div class="formula">Causal state at band k = Mamba(previous state, current terrain-band summary)</div></div>
<aside class="architecture-aside"><div class="card"><h2>Polar structure matches the task</h2><p class="input-channels">Radius is non-periodic distance from the transmitter. Angle wraps around the transmitter. The radial Mamba is causal; angular convolutions are circular.</p></div><div class="card fact"><strong>441,872 parameters</strong><p>Selected causal-Mamba pilot checkpoint; training used BF16 and effective batch 16.</p></div><div class="card fact"><strong>No oracle signal center</strong><p>This terrain-only model receives no path-loss target pixels as input and makes no free-space subtraction.</p></div></aside></div>
<div class="caution"><strong>Scope:</strong> fixed 256-angle polar grid and canonical-pixel coordinates. This experiment tests radial generalization, not verified meter-scale or 1024×1024 accuracy.</div><footer class="footer"><span>Selected causal Mamba · source checkpoint SHA-256 """ + checkpoint_sha[:16] + "…</span><span>1 / 3</span></footer></section>"""

    slide2 = f"""<section class="slide" id="slide-2"><p class="kicker">02 / Training and extrapolation result</p>
<h1>Causal Mamba won its short pilot; longer fitting improved the inner map but hurt the outer range</h1>
<p class="subtitle">Select the checkpoint on beyond-extent validation, then inspect the frozen checkpoint on the historical test terrains.</p>
<div class="mamba-rows"><div class="card"><h2>One Mamba, one pilot budget</h2><table><tbody>
<tr><th>Architecture</th><td>Causal radial Mamba, local polar encoder/decoder</td></tr><tr><th>Training support</th><td>r &lt; 64; terrain-only inputs</td></tr><tr><th>Optimization</th><td>AdamW, BF16, effective batch 16, seed 42</td></tr><tr><th>Checkpoint selection</th><td>Beyond-extent validation RMSE, 64 ≤ r &lt; 128</td></tr><tr><th>Pilot</th><td>1,000 successful updates</td></tr><tr><th>Continuation</th><td>20,000 updates; stopped after validation plateau</td></tr></tbody></table>
<p class="study-note">The selected checkpoint remained the pilot at 1,000 updates; the 20,000-update patience stop does not mean outer-range accuracy converged.</p></div>
<div class="card"><h2>Validation shows the range trade-off</h2><table><thead><tr><th>Updates</th><th>Outer RMSE<br>64–128</th><th>Outer gain bias</th><th>Inner RMSE<br>32–64</th></tr></thead><tbody>
<tr><th>1,000 · selected</th><td class="highlight">{metrics['pilot_validation_rmse_db']:.2f} dB</td><td>+{metrics['pilot_validation_bias_db']:.2f} dB</td><td>{metrics['pilot_inner_validation_rmse_db']:.2f} dB</td></tr>
<tr><th>10,000</th><td>{metrics['tenk_validation_rmse_db']:.2f} dB</td><td>+{metrics['tenk_validation_bias_db']:.2f} dB</td><td>{metrics['tenk_inner_validation_rmse_db']:.2f} dB</td></tr>
<tr><th>20,000 · stopped</th><td>{metrics['final_validation_rmse_db']:.2f} dB</td><td>+{metrics['final_validation_bias_db']:.2f} dB</td><td>{metrics['final_inner_validation_rmse_db']:.2f} dB</td></tr></tbody></table>
<p class="study-note">On 7,568 historical test scenes, the selected Mamba scored <b>{metrics['test_rmse_db']:.2f} dB RMSE</b>, <b>{metrics['test_mae_db']:.2f} dB MAE</b>, and <b>+{metrics['test_bias_db']:.2f} dB</b> mean gain bias.</p></div></div>
<div class="caution"><strong>Interpretation:</strong> Outer-range error increased as inner-range validation improved. Test terrains were inspected in earlier studies, so this is descriptive—not a fresh holdout. No 1024×1024 labels or physical-distance calibration are available.</div>
<footer class="footer"><span>Beyond-extent checkpoint chosen on validation · gain error converted with ×87</span><span>2 / 3</span></footer></section>"""

    rows = []
    for number, example in enumerate(examples, 1):
        panels = "".join(f'<img src="{example["panels"][label]["uri"]}" alt="{escape(label)} for {escape(example["name"])}">' for label in LABELS)
        rows.append(f'<article class="mamba-row"><div class="mamba-label"><span class="percentile">Near p{example["requested_percentile"]:.0f}</span><strong>{example["rmse_db"]:.2f} dB</strong><small>{escape(example["name"])}</small></div>{panels}</article>')
    slide3 = """<section class="slide examples-slide" id="slide-3"><p class="kicker">03 / Five held-out examples from causal Mamba</p>
<h1>Terrain shadows and outer-range errors vary across five distinct test scenes</h1>
<p class="subtitle">Scenes are selected near the 10th, 30th, 50th, 70th and 90th percentiles of per-scene RMSE in the beyond-training annulus. Dark buildings are excluded from scoring.</p>
<div class="mamba-cases"><div class="mamba-head"><span>Outer-annulus RMSE</span><span>Terrain</span><span>Ground truth</span><span>Causal Mamba</span><span>Absolute error</span><span>Signed error</span></div>""" + "".join(rows) + f"""</div>
<div class="mamba-legend"><div><b>Encoded gain · truth and prediction</b><div class="mamba-bar gain-gradient"></div>−162 to −75 dB display scale</div><div><b>Absolute error</b><div class="mamba-bar mamba-absolute"></div>0 to ≥30 dB; outer annulus only</div><div><b>Signed error</b><div class="mamba-bar mamba-signed"></div>Blue: under-prediction · red: over-prediction</div></div>
<p class="study-note"><span class="ring-key"></span>Gold ring: r = 64 training limit · dark ring: r = 128 evaluation edge. Color limits are for display; RMSE uses unclipped model outputs.</p>
<footer class="footer"><span>Selected 1,000-update Mamba checkpoint · five distinct terrain groups · historical test set</span><span>3 / 3</span></footer></section>"""

    nav_script = """<nav aria-label="Slide navigation"><button id="previous">‹</button><span id="counter">1 / 3</span><button id="next">›</button></nav><script>(()=>{const s=[...document.querySelectorAll('.slide')];let i=0;function show(n){i=Math.max(0,Math.min(s.length-1,n));s.forEach((x,j)=>x.classList.toggle('active',i===j));document.querySelector('#counter').textContent=`${i+1} / ${s.length}`;history.replaceState(null,'','#'+(i+1))}document.querySelector('#previous').onclick=()=>show(i-1);document.querySelector('#next').onclick=()=>show(i+1);onkeydown=e=>{if(e.key==='ArrowRight'||e.key==='PageDown')show(i+1);if(e.key==='ArrowLeft'||e.key==='PageUp')show(i-1)};onresize=()=>document.documentElement.style.setProperty('--scale',Math.min(innerWidth/1600,innerHeight/1000));onresize();show((Number(location.hash.slice(1))||1)-1)})();</script>"""
    return ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\"><title>Causal radial Mamba for terrain-to-path-loss extrapolation</title><style>" + css + "</style></head><body>" + slide1 + slide2 + slide3 + nav_script + "</body></html>")


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to export selected-checkpoint predictions")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    config = json.loads((RUN / "training_config.json").read_text(encoding="utf-8"))
    manifest = json.loads((RUN / "split.json").read_text(encoding="utf-8"))
    if manifest != cli.inventory(cli.load_config(cli.DEFAULT_CONFIG)):
        raise ValueError("Mamba checkpoint dataset split no longer matches")
    checkpoint_path = RUN / "best.pt"
    checkpoint_sha = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    result = json.loads((SUITE / "result.json").read_text(encoding="utf-8"))
    if result["winner_test"]["checkpoint_sha256"] != checkpoint_sha:
        raise ValueError("Selected Mamba checkpoint differs from its frozen evaluation")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = CausalBandNet(**config["model"]).cuda().eval().requires_grad_(False)
    model.load_state_dict(checkpoint["model"], strict=True)
    test_names = manifest["splits"]["test"]
    source = RolloutDataset(test_names, config["data"], 256)
    records = gather_records(model, source, config)
    selected = select_examples(records)
    examples = export_examples(model, source, selected, config)
    history = json.loads((RUN / "history.json").read_text(encoding="utf-8"))
    by_updates = {item["updates"]: item["validation"] for item in history}
    pilot = by_updates[1000]["regions"]
    tenk = by_updates[10000]["regions"]
    final = by_updates[20000]["regions"]
    test = result["winner_test"]["regions"]
    metrics = {
        "pilot_validation_rmse_db": pilot["beyond_extent"]["annulus"]["rmse_db"],
        "pilot_validation_bias_db": pilot["beyond_extent"]["annulus"]["mean_gain_error_db"],
        "pilot_inner_validation_rmse_db": pilot["in_extent"]["annulus"]["rmse_db"],
        "tenk_validation_rmse_db": tenk["beyond_extent"]["annulus"]["rmse_db"],
        "tenk_validation_bias_db": tenk["beyond_extent"]["annulus"]["mean_gain_error_db"],
        "tenk_inner_validation_rmse_db": tenk["in_extent"]["annulus"]["rmse_db"],
        "final_validation_rmse_db": final["beyond_extent"]["annulus"]["rmse_db"],
        "final_validation_bias_db": final["beyond_extent"]["annulus"]["mean_gain_error_db"],
        "final_inner_validation_rmse_db": final["in_extent"]["annulus"]["rmse_db"],
        "test_rmse_db": test["beyond_extent"]["annulus"]["rmse_db"],
        "test_mae_db": test["beyond_extent"]["annulus"]["mae_db"],
        "test_bias_db": test["beyond_extent"]["annulus"]["mean_gain_error_db"],
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    html = build_html(examples, metrics, checkpoint_sha,
                      hashlib.sha256("\n".join(test_names).encode()).hexdigest())
    output_path = OUTPUT / "index.html"
    output_path.write_text(html, encoding="utf-8")
    metadata = {"checkpoint_sha256": checkpoint_sha, "split_sha256": hashlib.sha256("\n".join(test_names).encode()).hexdigest(),
                "samples": len(records), "selection": "Per-scene RMSE over valid outdoor pixels at 64 <= r < 128; p10/p30/p50/p70/p90; distinct terrain groups",
                "metrics": metrics, "examples": [{key: value for key, value in item.items() if key != "panels"} for item in examples]}
    (EXAMPLES / "manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"deck": str(output_path), "examples": len(examples), "metrics": metrics,
                      "checkpoint_sha256": checkpoint_sha}, indent=2))


if __name__ == "__main__":
    main()
