import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location(
    "presentation",
    Path(__file__).resolve().parents[1] / "src/python/build_results_presentation.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class PresentationTests(unittest.TestCase):
    keys = ("radiounet", "pmnet", "mamba", "polar_transformer")

    def make_data(self, original_split=False):
        samples = [{"filename": f"{rank}_1_unwrap.png"} for rank in range(1, 4)]
        metrics = {
            "rmse_db": 1.46, "mae_db": 0.9,
            "p95_absolute_error_db": 3.1, "within_2db_percent": 88,
            "within_0_5db_percent": 72.3,
        }
        protocol = {
            "samples": 5624 if original_split else 8437,
            "holdout_samples": 5624 if original_split else 6413,
            "image_samples": samples,
            "validation_split_sha256": "split",
        }
        if original_split:
            protocol["evaluation_split"] = "original_cartesian_10_percent"
            protocol["validation_split_sha256"] = MODULE.AXIAL_SNAPSHOT["test"]["split_sha256"]
        return {
            "protocol": protocol,
            "models": {
                key: {
                    "label": "<test>" if key == "radiounet" else key,
                    "parameters": 4_020_741,
                    "input_channels": 2 if key == "pmnet" else 1,
                    "full_validation": metrics,
                    "comparison_holdout": metrics,
                    "checkpoint": "/test",
                    "checkpoint_sha256": "hash",
                    "validation_split_sha256": protocol["validation_split_sha256"],
                    "image_samples": [
                        {"rank": rank, "filename": sample["filename"], "rmse_db": 1.46}
                        for rank, sample in enumerate(samples, 1)
                    ],
                }
                for key in self.keys
            },
        }

    def render(self, data, timing=None, mask=False):
        comparison_json = json.dumps(data)
        timing_json = json.dumps(timing) if timing is not None else None
        image_names = {
            f"sample-{rank}-{suffix}.png"
            for rank in range(1, 4)
            for suffix in ("ground-truth", "mamba", "polar_transformer")
        }

        def fake_read_text(path, *args, **kwargs):
            if path.name == "comparison.json":
                return comparison_json
            if path.name == "timing.json" and timing_json is not None:
                return timing_json
            raise FileNotFoundError(path)

        def fake_read_bytes(path, *args, **kwargs):
            if path.name in image_names or path.name == "mask-application.png":
                return b"png"
            raise FileNotFoundError(path)

        def fake_exists(path):
            return (path.name == "timing.json" and timing_json is not None) or (
                path.name == "mask-application.png" and mask
            )

        with (
            patch.object(Path, "read_text", fake_read_text),
            patch.object(Path, "read_bytes", fake_read_bytes),
            patch.object(Path, "exists", fake_exists),
        ):
            return MODULE.build(Path("fixture"))

    def test_self_contained_four_slides_nine_images_legacy_split_and_tbd(self):
        html = self.render(self.make_data())
        self.assertEqual(html.count('<section class="slide'), 4)
        self.assertEqual(html.count("data:image/png;base64,"), 9)
        self.assertNotIn("@@", html)
        self.assertIn("&lt;test&gt;", html)
        self.assertIn("1.460", html)
        self.assertIn("RMSE (8437)", html)
        self.assertIn("RMSE (6413)", html)
        self.assertIn("Within &plusmn;0.5 dB", html)
        self.assertIn("<td>72.3%</td>", html)
        self.assertNotIn("Within &plusmn;2 dB", html)
        self.assertNotIn("<td>88.0%</td>", html)
        self.assertIn("Timing measurements TBD", html)
        self.assertIn("Mean training<br>s / update", html)
        self.assertIn("color-scheme:light", html)
        css = html.split("<style>", 1)[1].split("</style>", 1)[0]
        self.assertNotIn("{{", css)
        self.assertIn(":root{", css)
        self.assertIn("How axial attention represents the polar environment", html)
        self.assertIn("Model comparison results", html)
        self.assertIn("Predicted radio maps for three example scenes", html)
        self.assertIn("How the bottlenecks compare after 10,000 updates", html)
        self.assertIn(f"{MODULE.AXIAL_SNAPSHOT['tuning_rmse_db']:.3f} dB", html)
        self.assertIn(f"at update {MODULE.AXIAL_SNAPSHOT['global_step']:,}", html)
        self.assertIn("Final checkpoint at update", html)
        self.assertNotIn('<script src=', html)
        self.assertNotIn("<link ", html)

    def test_test_set_design_caveats_references_and_optional_mask(self):
        html = self.render(self.make_data(original_split=True), mask=True)
        self.assertEqual(html.count('<section class="slide'), 4)
        self.assertEqual(html.count("data:image/png;base64,"), 10)
        self.assertIn("Model comparison results", html)
        self.assertIn("Test set<br>RMSE (5624)", html)
        self.assertNotIn("Original 10%", html)
        self.assertNotIn("RMSE (8437)", html)
        self.assertNotIn("RMSE (6413)", html)
        self.assertIn("seed-42 Cartesian 10% split", html)
        self.assertIn("not an independent Transformer test set", html)
        self.assertIn("Some evaluated images may have been used to train the Transformer", html)
        self.assertIn("Augmentation occurred before splitting", html)
        self.assertIn("original checkpoint membership is unknown", html)
        self.assertIn('alt="Illustration of the evaluation mask:', html)
        self.assertIn('width="1800" height="435"', html)
        self.assertIn("https://arxiv.org/abs/1709.01889", html)
        self.assertIn("https://arxiv.org/abs/2007.10588", html)
        self.assertIn("https://arxiv.org/abs/1807.03247", html)
        self.assertIn("https://arxiv.org/abs/1912.12180", html)
        self.assertIn("https://arxiv.org/abs/2003.07853", html)
        self.assertIn('href="polar-axial-finetune.md"', html)
        self.assertNotIn('href="docs/polar-axial-finetune.md"', html)
        self.assertIn("do not imply an exact reproduction", html)
        self.assertIn("completed full-network fine-tuning", html)
        self.assertIn("context 1e-4, decoder/head 3e-5, encoder 2e-6", html)
        self.assertIn("optimizer, and RNG state", html)
        self.assertIn("four CNN stages with three downsamplings", html)

    def test_missing_half_db_accuracy_is_tbd_not_legacy_metric(self):
        data = self.make_data(original_split=True)
        for model in data["models"].values():
            model["comparison_holdout"].pop("within_0_5db_percent", None)
        html = self.render(data)
        self.assertIn("Within &plusmn;0.5 dB", html)
        self.assertNotIn("Within &plusmn;2 dB", html)
        self.assertNotIn("<td>88.0%</td>", html)
        self.assertEqual(html.count("<td>TBD</td>"), 12)

    def test_timing_values_and_protocol_are_rendered(self):
        timing = {
            "models": {
                "radiounet": {
                    "inference_ms_per_image": 1.25,
                    "training_seconds_per_update": 3.5,
                },
                "pmnet": {
                    "inference_ms_per_image": None,
                    "training_seconds_per_update": 4.125,
                },
            },
            "protocol": {
                "description": "Measured on one GPU.",
                "inference_includes_reconstruction": True,
            },
        }
        html = self.render(self.make_data(original_split=True), timing=timing)
        self.assertIn("<td>1.25</td><td>3.500</td>", html)
        self.assertIn("<td>TBD</td><td>4.125</td>", html)
        self.assertIn("Measured on one GPU.", html)
        self.assertIn("Polar Transformer inference includes FP32 Cartesian reconstruction.", html)
        self.assertIn("Missing timing values are shown as TBD.", html)

    def test_slide_one_spotlights_axial_score_in_description_and_graph(self):
        html = self.render(self.make_data())
        slide1 = html.split('id="architecture"', 1)[1].split('<section class="slide"', 1)[0]
        lead = slide1.split('<p class="lead">', 1)[1].split("</p>", 1)[0]
        svg = slide1.split("<svg", 1)[1].split("</svg>", 1)[0]
        score = MODULE._metric(MODULE.AXIAL_SNAPSHOT["tuning_rmse_db"])
        self.assertIn(f"{score} dB", lead)
        self.assertIn(f"at update {MODULE.AXIAL_SNAPSHOT['global_step']:,}", lead)
        self.assertIn(f"{score} dB RMSE", svg)
        self.assertIn("(final fine-tune)", svg)
        self.assertIn(f"update {MODULE.AXIAL_SNAPSHOT['global_step']:,}", svg)
        self.assertIn('class="axial-score-badge"', svg)
        self.assertNotIn("Transformer + ASPP", slide1.split('<p class="note">', 1)[0])
    def test_missing_model_rejected(self):
        data = {"protocol": {"samples": 8437, "holdout_samples": 6413}, "models": {}}
        with self.assertRaises(ValueError):
            self.render(data)

    def test_axial_bottleneck_replaces_parallel_architecture(self):
        html = self.render(self.make_data(original_split=True))
        architecture = html.split('<section class="slide active"', 1)[1].split('</section>', 1)[0]
        self.assertIn('<div class="method-layout"><div><ol class="features">', html)
        self.assertIn(".features{display:grid;grid-template-columns:1fr;", html)
        self.assertIn('viewBox="0 0 620 570"', html)
        self.assertEqual(architecture.count('<li>'), 6)
        self.assertIn("4.09M", architecture)
        self.assertIn("Radial attention · 32 positions · 4 heads", architecture)
        self.assertIn("Angular attention · 96 positions · 4 heads", architecture)
        self.assertIn("Channel MLP · 240 → 720 → 240", architecture)
        self.assertIn("residual connections within each sublayer", architecture)
        self.assertIn("96 sequences of length 32", architecture)
        self.assertIn("32 sequences of length 96", architecture)
        self.assertNotIn("ASPP", architecture)
        self.assertNotIn("Concatenate 720", architecture)
        self.assertNotIn('class="bottleneck-bypass"', architecture)

    def test_bottleneck_slide_only_contains_the_matched_10k_comparison(self):
        html = self.render(self.make_data())
        slide = html.split('id="bottleneck-results"', 1)[1].split('</section>', 1)[0]
        self.assertIn("10,000-update context comparison", slide)
        self.assertEqual(slide.count('<table>'), 1)
        self.assertEqual(slide.count('<tr>'), 5)
        self.assertIn("Axial Mamba", slide)
        self.assertIn("3.492", slide)
        self.assertIn("3.501", slide)
        self.assertIn("historical split leakage", slide)
        self.assertNotIn("Untouched", slide)
        self.assertNotIn("ASPP routing screen", html)
        self.assertNotIn("extrapolation", html)
        self.assertNotIn(f"{MODULE.AXIAL_SNAPSHOT['tuning_rmse_db']:.3f} dB", slide)
        self.assertEqual(slide.count('<article class="intuition-card">'), 4)
        for label in ("Transformer + ASPP", "Axial attention", "Large-kernel convolution", "Axial Mamba"):
            self.assertIn(f'<b>{label}</b>', slide)
        self.assertIn("What each bottleneck is doing", slide)

    def test_final_axial_test_score_is_in_comparison_table(self):
        html = self.render(self.make_data(original_split=True))
        comparison = html.split('id="comparison"', 1)[1].split('</section>', 1)[0]
        table = comparison.split('<table>', 1)[1].split('</table>', 1)[0]
        self.assertNotIn("Tuning RMSE", table)
        row = table.split('Axial attention <small>', 1)[1].split('</tr>', 1)[0]
        self.assertIn("4.09M parameters", row)
        self.assertIn(f"Final checkpoint at update {MODULE.AXIAL_SNAPSHOT['global_step']:,}", row)
        self.assertIn('<td>26.21<small>10k checkpoint</small></td>', row)
        self.assertIn('<td class="primary">1.454</td>', row)
        self.assertNotIn(f'{MODULE.AXIAL_SNAPSHOT["tuning_rmse_db"]:.3f}', row)
        self.assertIn('<td>0.865</td><td>3.062</td><td>53.1%</td>', row)
        self.assertIn(f"Final checkpoint at update {MODULE.AXIAL_SNAPSHOT['global_step']:,}", table)
        self.assertIn("timed separately on the earlier 10,000-update checkpoint", comparison)
        self.assertNotIn('<div class="result-banner">', comparison)
        self.assertNotIn(f"{MODULE.AXIAL_SNAPSHOT['tuning_rmse_db']:.3f}", comparison.split('<table>', 1)[0])
        self.assertIn("Transformer + ASPP (reference)", table)
        self.assertIn("final checkpoint at update 129,250", comparison)
        self.assertIn("output/polar-axial-final-test-20261216/checkpoint.pt", comparison)
        examples = html.split('id="examples"', 1)[1].split('</section>', 1)[0]
        self.assertIn("not the axial-attention model", examples)

    def test_axial_test_metrics_are_not_used_for_a_different_split(self):
        data = self.make_data(original_split=True)
        data["protocol"]["validation_split_sha256"] = "different-split"
        html = self.render(data)
        comparison = html.split('id="comparison"', 1)[1].split('</section>', 1)[0]
        row = comparison.split('Axial attention <small>', 1)[1].split('</tr>', 1)[0]
        self.assertNotIn("1.454", row)
        self.assertNotIn("53.1%", row)
        self.assertIn("matched evaluation for this split is pending", comparison)

    def axial_manifest(self):
        return {
            "test": {
                **MODULE.AXIAL_SNAPSHOT["test"],
                "global_step": 129250, "stage": "p4-cont-0011", "samples": 5624,
                "valid_pixels": 207450524,
            },
            "timing": {
                "mean_batch_seconds": 0.05168, "batch_size": 2,
                "repetitions": 20, "warmup_excluded": 5,
            },
            "examples": [
                {"rank": rank, "filename": f"{rank}_1_unwrap.png", "source_map": str(rank),
                 "group": "preselected" if rank <= 3 else "high_error",
                 "rmse_db": float(rank if rank <= 3 else 10 - rank)}
                for rank in range(1, 7)
            ],
        }

    def test_axial_deck_restores_baselines_and_bottlenecks_and_keeps_six_scenes(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "examples.json").write_text(json.dumps(self.axial_manifest()), encoding="utf-8")
            comparison = self.make_data(original_split=True)
            for key, name in (("radiounet", "RadioUNet"), ("pmnet", "PMNet v3"), ("mamba", "Legacy Mamba")):
                comparison["models"][key]["label"] = name
            (path / "comparison.json").write_text(json.dumps(comparison), encoding="utf-8")
            for rank in range(1, 7):
                for suffix in ("ground-truth", "axial-attention", "absolute-error"):
                    (path / f"sample-{rank}-{suffix}.png").write_bytes(b"png")
            html = MODULE.build_axial_deck(path, path)
        self.assertEqual(html.count('<section class="slide'), 4)
        results = html.split('id="test-results"', 1)[1].split('</section>', 1)[0]
        rows = results.split("<tbody>", 1)[1].split("</tbody>", 1)[0]
        self.assertEqual(rows.count("<tr "), 4)
        for name in ("RadioUNet", "PMNet v3", "Legacy Mamba"):
            self.assertIn(f'<tr class=""><th scope="row">{name}', rows)
        self.assertEqual(rows.count('class="best"'), 1)
        self.assertIn('<tr class="best"><th scope="row">Axial attention', rows)
        self.assertIn('<td>25.84</td><td>—</td><td class="primary">1.454</td>', rows)
        self.assertNotIn("Transformer + ASPP", results)
        self.assertIn("do not establish generalization to unseen source maps", results)
        examples = html.split('id="examples"', 1)[1].split('</section>', 1)[0]
        self.assertEqual(examples.count("data:image/png;base64,"), 18)
        self.assertEqual(examples.count('class="scene-card high-error"'), 3)
        self.assertIn("6.00 dB RMSE", examples)
        for rank in range(1, 7):
            for title in ("Ground truth", "Axial prediction", "Absolute error"):
                self.assertIn(f'alt="{title} for {rank}_1.png"', examples)
        self.assertIn(MODULE._bottleneck_results_slide(), html)

    def test_axial_deck_rejects_mismatched_checkpoint_split_or_duplicate_maps(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            manifest = path / "examples.json"
            data = self.axial_manifest()
            data["test"]["checkpoint_sha256"] = "different-checkpoint"
            manifest.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must match"):
                MODULE.build_axial_deck(path, path)
            data = self.axial_manifest()
            data["examples"][5]["source_map"] = data["examples"][0]["source_map"]
            manifest.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "distinct source maps"):
                MODULE.build_axial_deck(path, path)
            manifest.write_text(json.dumps(self.axial_manifest()), encoding="utf-8")
            comparison = self.make_data(original_split=True)
            comparison["models"]["mamba"]["validation_split_sha256"] = "different-split"
            (path / "comparison.json").write_text(json.dumps(comparison), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "same test split"):
                MODULE.build_axial_deck(path, path)


if __name__ == "__main__":
    unittest.main()
