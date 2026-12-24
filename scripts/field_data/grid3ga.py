"""Exploratory reader for the observed ASSET .3ga grid layout."""

from array import array
from dataclasses import dataclass
import math
from pathlib import Path
import struct
import sys

SIGNATURE = bytes.fromhex("75191202505f0000")
NO_DATA = -1001.0
LABELS = ("Best Server Signal (GSM)", "Best RSCP")


@dataclass
class Grid:
    path: Path
    width: int
    height: int
    crs: int
    origin_x: int
    origin_y: int
    spacing: int
    label: str
    payload: bytes
    values: array


def read_grid(path):
    """Read the layout observed in these files; this is not a vendor specification."""
    path = Path(path)
    data = path.read_bytes()
    if len(data) < 12 or data[:8] != SIGNATURE:
        raise ValueError(f"{path}: unexpected .3ga signature")
    name_len = struct.unpack_from("<I", data, 8)[0]
    header = 12 + name_len
    if not name_len or header + struct.calcsize("<IIIqqIIII") > len(data):
        raise ValueError(f"{path}: truncated header")
    _, _, crs, x, y, width, height, _, spacing = struct.unpack_from(
        "<IIIqqIIII", data, header
    )
    if not (0 < width < 10000 and 0 < height < 10000):
        raise ValueError(f"{path}: invalid grid dimensions")
    start = len(data) - width * height * 4 - 16
    if start < header + struct.calcsize("<IIIqqIIII") or data[-16:] != bytes(16):
        raise ValueError(f"{path}: unexpected payload or trailer")
    labels = [label for label in LABELS if label.encode() + b"\0" in data[:start]]
    if len(labels) != 1:
        raise ValueError(f"{path}: unrecognized or ambiguous layer label")
    payload = data[start:start + width * height * 4]
    values = array("f")
    if values.itemsize != 4:
        raise ValueError("This platform does not use 32-bit floats")
    values.frombytes(payload)
    if sys.byteorder != "little":
        values.byteswap()
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"{path}: non-finite signal value")
    if not any(value != NO_DATA for value in values):
        raise ValueError(f"{path}: grid contains no signal values")
    return Grid(path, width, height, crs, x, y, spacing, labels[0], payload, values)
