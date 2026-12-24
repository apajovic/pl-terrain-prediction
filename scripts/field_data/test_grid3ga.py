import base64
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

from grid3ga import NO_DATA, SIGNATURE, read_grid


def grid_bytes(values=(-70.5, NO_DATA, -90, -100)):
    name = b"example\0"
    header = SIGNATURE + struct.pack("<I", len(name)) + name
    header += struct.pack("<IIIqqIIII", 16, 16, 3909, 7454920, 4960520, 2, 2, 1, 40)
    header += b"Best Server Signal (GSM)\0"
    return header + struct.pack("<4f", *values) + bytes(16)


class GridReaderTests(unittest.TestCase):
    def test_reads_values_and_spatial_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "grid.3ga"
            path.write_bytes(grid_bytes())
            grid = read_grid(path)
            self.assertEqual((grid.width, grid.height, grid.crs, grid.spacing), (2, 2, 3909, 40))
            self.assertEqual((grid.origin_x, grid.origin_y), (7454920, 4960520))
            self.assertEqual(grid.label, "Best Server Signal (GSM)")
            self.assertEqual(list(grid.values), [-70.5, NO_DATA, -90, -100])

    def test_rejects_bad_layout_and_nonfinite_values(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "grid.3ga"
            for bad in (b"not a grid", grid_bytes()[:-1], grid_bytes((float("nan"), -1, -2, -3)),
                        grid_bytes((NO_DATA,) * 4)):
                path.write_bytes(bad)
                with self.subTest(data=bad[:12]), self.assertRaises(ValueError):
                    read_grid(path)

    def test_viewer_contains_payload_and_escapes_filename(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "<grid.3ga").write_bytes(grid_bytes())
            output = folder / "viewer.html"
            subprocess.run(
                [sys.executable, str(Path(__file__).with_name("build_grid_viewer.py")), str(folder), str(output)],
                check=True, capture_output=True, text=True,
            )
            text = output.read_text(encoding="utf-8")
            data = text.split("const layers = ", 1)[1].split(";\n", 1)[0]
            self.assertNotIn("<grid", data)
            layers = json.loads(data)
            self.assertEqual(layers[0]["name"], "<grid.3ga")
            self.assertEqual(layers[0]["valid"], 3)
            self.assertEqual(zlib.decompress(base64.b64decode(layers[0]["data"])), grid_bytes()[-32:-16])


if __name__ == "__main__":
    unittest.main()
