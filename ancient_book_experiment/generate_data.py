"""Prepare aligned clean and artificially degraded ancient-book inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import PIL
from PIL import Image


HERE = Path(__file__).resolve().parent
PAGES = {"jiaxu": "jiaxu.jpg", "bencao": "bencao.png",
         "chengjia": "chengjia.png", "diamond": "diamond.jpg"}
SIZES = (8, 16, 32)
CONDITIONS = ("clean", "damaged")
SHUFFLE_SEED = 42
DAMAGE_SEED = 2026
BRIGHTNESS_SHIFT = 12
STAIN_DEPTH = (16, 24, 32)


def normalize(path):
    """Retain the whole image and make its width a multiple of 32."""
    with Image.open(path) as source:
        rgb = source.convert("RGB")
    width = min(768, ((rgb.width + 16) // 32) * 32)
    if width < 64:
        raise ValueError(f"Image too narrow for two columns per strip at n=32: {path}")
    height = round(rgb.height * width / rgb.width)
    return np.array(rgb.resize((width, height), Image.Resampling.LANCZOS))


def add_damage(page, n):
    """Apply a brightness shift and a soft brown stain to one quarter of the strips."""
    rng = np.random.default_rng(np.random.SeedSequence([DAMAGE_SEED, n]))
    damaged = page.copy()
    width = page.shape[1] // n
    height = page.shape[0]
    y = (np.arange(height) + 0.5)[:, None] / height
    x = (np.arange(width) + 0.5)[None, :] / width
    operations = []
    for strip in sorted(rng.choice(n, size=n // 4, replace=False).tolist()):
        shift = int(rng.choice((-BRIGHTNESS_SHIFT, BRIGHTNESS_SHIFT)))
        center_x = float(rng.choice((0.10, 0.90)))
        center_y = float(rng.uniform(0.2, 0.8))
        radius_squared = ((x - center_x) / 0.65)**2 + ((y - center_y) / 0.16)**2
        stain = np.maximum(1 - radius_squared, 0)**2
        box = np.s_[:, strip * width:(strip + 1) * width, :]
        values = page[box].astype(np.float64) + shift - stain[:, :, None] * STAIN_DEPTH
        damaged[box] = np.clip(np.rint(values), 0, 255).astype(np.uint8)
        operations.append({"original_strip": strip, "brightness_shift": shift,
                           "stain_center_xy": [center_x, center_y]})
    return damaged, operations


def generate_dataset(output):
    output.mkdir(parents=True, exist_ok=False)
    records = {}
    for name, filename in PAGES.items():
        raw_path = HERE / "raw" / filename
        page = normalize(raw_path)
        Image.fromarray(page).save(output / f"{name}_clean.png")
        records[name] = {
            "source_file": filename, "source_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
            "normalized_width": page.shape[1], "normalized_height": page.shape[0],
            "damage": {},
        }
        for n in SIZES:
            degraded, operations = add_damage(page, n)
            Image.fromarray(degraded).save(output / f"{name}_damaged_n{n:02d}.png")
            records[name]["damage"][str(n)] = operations
    manifest = {
        "pages": records, "sizes": SIZES, "shuffle_seed": SHUFFLE_SEED, "damage_seed": DAMAGE_SEED,
        "brightness_shift_magnitude": BRIGHTNESS_SHIFT, "stain_depth_rgb": STAIN_DEPTH,
        "stain_radii_xy": [0.65, 0.16], "numpy": np.__version__, "pillow": PIL.__version__,
    }
    (output / "dataset.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New dataset directory")
    generate_dataset(parser.parse_args().output)
