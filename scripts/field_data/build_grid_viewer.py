#!/usr/bin/env python3
"""Build a self-contained offline viewer for observed .3ga signal grids."""

import argparse
import base64
import json
from pathlib import Path
import zlib

from grid3ga import NO_DATA, read_grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="directory containing .3ga files")
    parser.add_argument("output", type=Path, help="output HTML file")
    args = parser.parse_args()
    paths = sorted(args.data_dir.glob("*.3ga"))
    if not paths:
        parser.error(f"no .3ga files found in {args.data_dir}")
    layers = []
    for path in paths:
        grid = read_grid(path)
        valid = [value for value in grid.values if value != NO_DATA]
        layers.append({
            "name": path.name, "width": grid.width, "height": grid.height,
            "kind": grid.label, "min": min(valid), "max": max(valid),
            "valid": len(valid),
            "data": base64.b64encode(zlib.compress(grid.payload, 9)).decode("ascii"),
        })
        print(f"{path.name}: {grid.width}x{grid.height}, {len(valid)} valid")
    template = Path(__file__).with_name("grid_viewer.html").read_text(encoding="utf-8")
    # Filenames must not be able to terminate the inline script.
    serialized = json.dumps(layers, separators=(",", ":")).replace("<", "\\u003c")
    args.output.write_text(template.replace("__LAYERS__", serialized), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
