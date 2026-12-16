"""Checks for unbiased example selection, masked visuals, and a standalone deck."""

import base64
from html.parser import HTMLParser
import io
import unittest

import numpy as np
from PIL import Image

from .build_deck import PANEL_LABELS, build_html, colorize, render_panels, select_examples
from .data import scene_group


class DeckParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.slides, self.cases, self.images, self.external = [], [], [], []

    def handle_starttag(self, tag, attributes):
        attributes = dict(attributes)
        if tag == "section" and "slide" in attributes.get("class", "").split():
            self.slides.append(attributes["id"])
        if "data-case" in attributes:
            self.cases.append(attributes["data-case"])
        if tag == "img" and attributes.get("src"):
            self.images.append(attributes["src"])
        if (tag == "script" and "src" in attributes) or (tag == "link" and "href" in attributes):
            self.external.append(attributes)


class DeckTests(unittest.TestCase):
    def test_examples_are_rank_selected_and_never_repeat_terrain(self):
        records = [{"name": f"{i//8}_{i%8}.png", "rmse_db": float(i)} for i in range(80)]
        selected = select_examples(list(reversed(records)))
        self.assertEqual(len(selected), 5)
        self.assertEqual(len({scene_group(row["name"]) for row in selected}), 5)
        self.assertEqual([row["rmse_db"] for row in selected], [8, 24, 40, 55, 71])
        with self.assertRaises(ValueError):
            select_examples(records[:8])

    def test_missing_center_and_error_masks_are_visually_distinct(self):
        yy, xx = np.mgrid[:32, :32]
        radius = np.hypot(yy - 16, xx - 16)
        target = np.full((32, 32), 0.5)
        inner = radius < 8
        scored = (radius >= 8) & (radius < 16)
        panels = render_panels(
            np.zeros((32, 32)), target, target + 0.1, target * inner,
            inner, scored, np.ones((32, 32)), 8,
        )
        self.assertEqual(tuple(panels), PANEL_LABELS)
        error = np.array(panels["Absolute error"])
        self.assertTrue(np.array_equal(error[16, 20], [233, 238, 243]))
        self.assertFalse(np.array_equal(error[16, 28], [233, 238, 243]))
        known = np.array(panels["Known center only"])
        truth = np.array(panels["Ground truth"])
        self.assertFalse(np.array_equal(known[16, 28], truth[16, 28]))
        self.assertTrue(np.array_equal(known[16, 20], truth[16, 20]))

    def test_nonfinite_maps_fail_instead_of_producing_misleading_colors(self):
        with self.assertRaises(ValueError):
            colorize(np.array([[np.nan]]), ("#000000", "#ffffff"))

    def test_html_contains_six_slides_and_twenty_five_embedded_panels(self):
        buffer = io.BytesIO()
        Image.new("RGB", (8, 8), "white").save(buffer, format="PNG")
        uri = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        examples = [{
            "name": f"{i}_1.png", "rmse_db": 3 + i, "requested_percentile": 10 + 20 * i,
            "images": [{"label": label, "uri": uri} for label in PANEL_LABELS],
        } for i in range(5)]
        history = [{
            "epoch": i + 1, "train_loss": 0.05 - i * 0.005, "epoch_seconds": 120,
            "validation": {"metrics": {"network": {"annulus": {"rmse_normalized": 0.1 - i * 0.01}}}},
        } for i in range(3)]
        result = {stage: {
            "samples": 500,
            "metrics": {name: {"annulus": {"rmse_normalized": 0.1}} for name in (
                "network", "boundary_hold", "fitted_log_distance",
            )},
        } for stage in ("in-scale", "transfer")}
        result["training"] = {"epochs": 3}
        config = {"training": {"batch_size": 16, "seed": 42, "learning_rate": 0.0003}}
        html = build_html(config, result, history, examples, 303513, "abc123", {
            "train": 1000, "validation": 200,
        })
        parser = DeckParser()
        parser.feed(html)
        self.assertEqual(parser.slides, ["slide-1", "slide-2", "slide-3", "slide-4", "slide-5", "slide-6"])
        self.assertEqual(parser.cases, ["1", "2", "3", "4", "5"])
        self.assertEqual(len(parser.images), 25)
        self.assertFalse(parser.external)
        self.assertTrue(all(source.startswith("data:image/png;base64,") for source in parser.images))
        self.assertIn("8.70", html)
        self.assertIn("Beyond-extent validation and test: pending", html)
        self.assertIn("in-extent validation scores", html)
        self.assertIn("Causal Mamba won the matched pilot", html)
        self.assertIn("7.08", html)
        self.assertIn("13.91 dB", html)
        self.assertNotIn("@@", html)


if __name__ == "__main__":
    unittest.main()
