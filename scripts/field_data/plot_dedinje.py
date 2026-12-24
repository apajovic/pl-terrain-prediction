#!/usr/bin/env python3
"""Plot the Dedinje surveys or experimental .3ga overlays on Copernicus GLO-30."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LightSource, Normalize
import numpy as np
from PIL import Image

from grid3ga import NO_DATA, read_grid


def load_surveys(root):
    files = [root / f"BG22D{i}.txt" for i in range(1, 4)]
    measurements = []
    for path in files:
        rows = np.loadtxt(path, delimiter="\t", ndmin=2)
        if rows.shape[1] != 3 or not np.isfinite(rows).all():
            raise ValueError(f"{path}: expected three finite numeric columns")
        if np.any(np.abs(rows[:, 0]) > 180) or np.any(np.abs(rows[:, 1]) > 90):
            raise ValueError(f"{path}: coordinates outside geographic bounds")
        measurements.append(rows)
    site = {}
    for line in (root / "BG22D1.hd").read_text().splitlines():
        key, _, value = line.partition(" ")
        site[key] = value
    return files, measurements, (float(site["SITE_LONGITUDE"]), float(site["SITE_LATITUDE"]))


def grid_coordinates(root):
    from pyproj import CRS, Transformer

    grids = [read_grid(root / f"BG22D{i}.3ga") for i in range(1, 4)]
    first = grids[0]
    header = (first.crs, first.origin_x, first.origin_y, first.width, first.height, first.spacing)
    if first.crs != 3909 or first.spacing != 40:
        raise ValueError("Expected the observed EPSG:3909 / 40 m BG22 grid header")
    if any((g.crs, g.origin_x, g.origin_y, g.width, g.height, g.spacing) != header for g in grids):
        raise ValueError("BG22 grids do not share the expected spatial metadata")
    if any(g.label != "Best Server Signal (GSM)" for g in grids):
        raise ValueError("Expected GSM signal grids")
    # Serbia-specific EPSG transformation 9486, not the generic EPSG:3909 default.
    crs = CRS.from_proj4(
        "+proj=tmerc +lat_0=0 +lon_0=21 +k=0.9999 +x_0=7500000 +y_0=0 "
        "+ellps=bessel +towgs84=577.84843,165.45019,390.43652,"
        "-4.93131,0.96052,13.05072,7.86546 +units=m +no_defs"
    )
    projector = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    x, y = np.meshgrid(
        first.origin_x + np.arange(first.width + 1) * first.spacing,
        first.origin_y - np.arange(first.height + 1) * first.spacing,
    )
    lon, lat = projector.transform(x, y)
    return grids, lon, lat


def read_terrain(path, bounds):
    tile = Image.open(path)
    if tile.size != (3600, 3600):
        raise ValueError("Expected the Copernicus GLO-30 N44 E020 tile")
    px, py, _ = tile.tag_v2[33550]
    _, _, _, x0, y0, _ = tile.tag_v2[33922]
    if x0 != 20 or y0 != 45 or abs(px - 1 / 3600) > 1e-10 or abs(py - 1 / 3600) > 1e-10:
        raise ValueError("Unexpected GeoTIFF location or pixel spacing")
    west, south, east, north = bounds
    c0, c1 = int((west-x0)/px)-2, int((east-x0)/px)+3
    r0, r1 = int((y0-north)/py)-2, int((y0-south)/py)+3
    if min(c0, r0) < 0 or max(c1, r1) > 3600:
        raise ValueError("Plot extent exceeds the supplied elevation tile")
    terrain = np.asarray(tile.crop((c0, r0, c1, r1)), dtype=float)
    if not np.isfinite(terrain).all():
        raise ValueError("Unexpected non-finite terrain values")
    # The Copernicus COG uses pixel-is-point: tiepoints identify pixel centers.
    extent = (x0+(c0-.5)*px, x0+(c1-.5)*px, y0-(r1-.5)*py, y0-(r0-.5)*py)
    return terrain, extent, px, py


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="directory with the BG22 survey files")
    parser.add_argument("terrain", type=Path, help="Copernicus GLO-30 N44 E020 GeoTIFF")
    parser.add_argument("output", type=Path, help="output PNG file")
    parser.add_argument("--overlay", action="store_true", help="show experimental signal-grid overlays")
    args = parser.parse_args()

    files, surveys, (site_x, site_y) = load_surveys(args.data_dir)
    if args.overlay:
        grids, lon, lat = grid_coordinates(args.data_dir)
        bounds = (lon.min() - .001, lat.min() - .001, lon.max() + .001, lat.max() + .001)
        if not (bounds[0] < site_x < bounds[2] and bounds[1] < site_y < bounds[3]):
            raise ValueError("Transmitter falls outside the inferred grid")
    else:
        points = np.concatenate(surveys)
        bounds = (min(points[:, 0].min(), site_x) - .002,
                  min(points[:, 1].min(), site_y) - .002,
                  max(points[:, 0].max(), site_x) + .002,
                  max(points[:, 1].max(), site_y) + .002)

    terrain, extent, px, py = read_terrain(args.terrain, bounds)
    shade = LightSource(azdeg=315, altdeg=45).hillshade(
        terrain, vert_exag=1, dx=px * 111320 * np.cos(np.radians(site_y)), dy=py * 111320
    )
    zmin, zmax = np.percentile(terrain, [1, 99])
    plt.style.use("dark_background")
    fig, axs = plt.subplots(2, 2, figsize=(16, 8.5 if args.overlay else 11), constrained_layout=True)
    fig.suptitle("Dedinje: " + ("experimental signal-grid overlay" if args.overlay
                               else "surface elevation and field measurements"),
                 fontsize=18, fontweight="bold")
    for ax in axs.flat:
        ax.set_xlim(bounds[0], bounds[2])
        ax.set_ylim(bounds[1], bounds[3])
        ax.set_aspect(1 / np.cos(np.radians(site_y)))
        ax.set_xlabel("Longitude (degrees)")
        ax.set_ylabel("Latitude (degrees)")
        ax.tick_params(labelsize=8)
        ax.scatter(site_x, site_y, s=90, c="#ffdd57", marker="*",
                   edgecolors="black", linewidths=.7, zorder=5, label="Site")
    axs[0, 0].imshow(terrain, extent=extent, origin="upper", cmap="terrain",
                     vmin=zmin, vmax=zmax, interpolation="nearest", zorder=0)
    axs[0, 0].imshow(shade, extent=extent, origin="upper", cmap="gray", alpha=.28,
                     vmin=0, vmax=1, interpolation="nearest", zorder=1)
    axs[0, 0].set_title("Copernicus GLO-30 surface elevation")
    axs[0, 0].legend(loc="upper left", fontsize=8)
    fig.colorbar(ScalarMappable(norm=Normalize(zmin, zmax), cmap="terrain"),
                 ax=axs[0, 0], label="Surface elevation (m)", shrink=.82, extend="both")
    for index, (ax, path, points) in enumerate(zip([axs[0, 1], axs[1, 0], axs[1, 1]], files, surveys)):
        ax.imshow(shade, extent=extent, origin="upper", cmap="gray",
                  vmin=0, vmax=1, interpolation="nearest", zorder=0)
        if args.overlay:
            grid = grids[index]
            values = np.ma.masked_equal(
                np.asarray(grid.values).reshape(grid.height, grid.width), NO_DATA
            )
            color = ax.pcolormesh(lon, lat, values, shading="flat", cmap="turbo",
                                  vmin=-110, vmax=-35, alpha=.68, zorder=1, rasterized=True)
            ax.scatter(points[:, 0], points[:, 1], s=2.2, c="black", alpha=.7,
                       linewidths=0, zorder=3)
            ax.set_title(f"{path.stem}: predicted GSM signal + survey route")
            label = "Predicted signal (likely dBm)"
        else:
            color = ax.scatter(points[:, 0], points[:, 1], c=points[:, 2], s=9,
                               cmap="turbo", vmin=-110, vmax=-35, linewidths=0,
                               alpha=.85, zorder=2)
            ax.set_title(f"{path.stem}: {len(points):,} survey rows")
            label = "Signal (likely dBm)"
        fig.colorbar(color, ax=ax, label=label, shrink=.82, extend="both")
    note = ("Experimental: projected origin, 40 m pixels, row orientation and GPS datum are assumed, not verified. "
            "Black dots: survey points; star: site. Gray: no-data or terrain outside grid."
            if args.overlay else
            "Elevation is a surface model (includes vegetation and buildings), not bare earth. "
            "Site and measurement coordinate datum not confirmed; points may overlap.")
    fig.text(.5, -.008, note, ha="center", fontsize=9, color="#c9d1d9")
    fig.savefig(args.output, dpi=160, bbox_inches="tight")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
