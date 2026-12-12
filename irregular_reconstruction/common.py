"""Shared image, coordinate and result helpers; no ground-truth loading here."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


@dataclass
class Fragment:
    id: str
    rgb: np.ndarray
    mask: np.ndarray


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")


def translation(x, y):
    return np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], dtype=np.int64)


def rotation(shape, k):
    """Map input pixel (x,y) to np.rot90(input,k) pixel coordinates."""
    h, w = shape[:2]
    return np.array((
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[0, 1, 0], [-1, 0, w - 1], [0, 0, 1]],
        [[-1, 0, w - 1], [0, -1, h - 1], [0, 0, 1]],
        [[0, -1, h - 1], [1, 0, 0], [0, 0, 1]],
    )[k % 4], dtype=np.int64)


def inverse(matrix):
    return np.rint(np.linalg.inv(matrix)).astype(np.int64)


def rotation_index(matrix):
    for k in range(4):
        if np.array_equal(matrix[:2, :2], rotation((2, 2), k)[:2, :2]):
            return k
    raise ValueError("Only quarter-turn rigid transforms are supported")


def raster(fragment, pose):
    k = rotation_index(pose)
    origin = pose @ inverse(rotation(fragment.mask.shape, k))
    return (np.rot90(fragment.rgb, k), np.rot90(fragment.mask, k),
            int(origin[0, 2]), int(origin[1, 2]))


def load_fragments(directory):
    """Read RGBA files only. No manifest, original image or ground truth is used."""
    paths = sorted(Path(directory).glob("*.png"))
    if len(paths) < 2:
        raise ValueError("At least two RGBA PNG fragments are required")
    pieces = []
    for path in paths:
        with Image.open(path) as image:
            if image.mode != "RGBA":
                raise ValueError(f"Expected RGBA image with an explicit mask: {path}")
            rgba = np.array(image)
        if not np.isin(rgba[:, :, 3], [0, 255]).all():
            raise ValueError(f"Alpha must be binary (0 or 255): {path}")
        mask = rgba[:, :, 3] == 255
        if not mask.any():
            raise ValueError(f"Empty fragment: {path}")
        rgb = rgba[:, :, :3].copy()
        rgb[~mask] = 0
        pieces.append(Fragment(path.stem, rgb, mask))
    return pieces


def render(pieces, poses, path, max_pixels=25_000_000):
    layers = [raster(piece, poses[piece.id]) for piece in pieces if piece.id in poses]
    x0 = min(layer[2] for layer in layers)
    y0 = min(layer[3] for layer in layers)
    x1 = max(x + mask.shape[1] for _, mask, x, y in layers)
    y1 = max(y + mask.shape[0] for _, mask, x, y in layers)
    if (x1 - x0) * (y1 - y0) > max_pixels:
        raise ValueError("Predicted canvas is too large; inspect poses before rendering")
    canvas = np.full((y1 - y0, x1 - x0, 3), 235, dtype=np.uint8)
    coverage = np.zeros(canvas.shape[:2], dtype=np.uint16)
    for rgb, mask, x, y in layers:
        region = np.s_[y - y0:y - y0 + mask.shape[0], x - x0:x - x0 + mask.shape[1]]
        canvas[region][mask] = rgb[mask]
        coverage[region] += mask
    Image.fromarray(canvas).save(path)
    return {"origin_xy": [x0, y0], "width": x1 - x0, "height": y1 - y0,
            "overlap_pixels": int((coverage > 1).sum())}


def contact_sheet(pieces, path):
    size = 180
    columns = min(4, len(pieces))
    canvas = Image.new("RGB", (columns * size, ((len(pieces) + columns - 1) // columns) * size), "white")
    draw = ImageDraw.Draw(canvas)
    for index, piece in enumerate(pieces):
        rgba = np.dstack((piece.rgb, piece.mask.astype(np.uint8) * 255))
        image = Image.fromarray(rgba)
        image.thumbnail((size - 12, size - 30))
        x, y = index % columns * size, index // columns * size
        canvas.paste(image, (x + 6, y + 24), image)
        draw.text((x + 6, y + 5), piece.id, fill="black")
    canvas.save(path)
