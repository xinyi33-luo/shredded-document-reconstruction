"""Generate warped Voronoi fragments, with exact pixel partition and quarter turns."""

import argparse
import hashlib
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "irregular_reconstruction"

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from .common import Fragment, contact_sheet, inverse, render, rotation, translation, write_json


def partition(shape, n, seed, roughness):
    """Voronoi regions in a smoothly warped coordinate field, split into components.

    The actual number can exceed n when a warped region becomes disconnected.
    No pixel is deleted or shared. Only observable masks are passed to the solver.
    """
    h, w = shape
    if not 2 <= n <= h * w:
        raise ValueError("pieces must be between 2 and the number of pixels")
    if not np.isfinite(roughness) or not 0 <= roughness <= 0.5:
        raise ValueError("roughness must be between 0 and 0.5")
    rng = np.random.default_rng(seed)
    # Farthest-of-random-candidates sampling avoids extremely tiny initial cells.
    sites = [rng.uniform([0, 0], [w - 1, h - 1])]
    for _ in range(n - 1):
        candidates = rng.uniform([0, 0], [w - 1, h - 1], size=(32, 2))
        distances = cKDTree(sites).query(candidates)[0]
        sites.append(candidates[np.argmax(distances)])
    yy, xx = np.mgrid[:h, :w].astype(float)
    scale = np.sqrt(h * w / n)
    for field in (xx, yy):
        noise = ndimage.gaussian_filter(rng.normal(size=(h, w)), max(1, scale / 6))
        field += noise / max(float(noise.std()), 1e-12) * roughness * scale
    regions = cKDTree(sites).query(np.column_stack((xx.ravel(), yy.ravel())))[1].reshape(h, w)
    labels = np.full((h, w), -1, dtype=np.int32)
    count = 0
    for index in range(n):
        connected, number = ndimage.label(regions == index)
        for component in range(1, number + 1):
            labels[connected == component] = count
            count += 1
    if count < 2 or (labels < 0).any():
        raise ValueError("Invalid partition; use a larger input or fewer pieces")
    return labels, count


def generate(image_path, output, pieces=8, seed=42, max_size=256,
             roughness=0.12, rotations="quarter"):
    output = Path(output)
    if rotations not in ("none", "quarter"):
        raise ValueError("rotations must be none or quarter")
    if max_size < 32:
        raise ValueError("max_size must be at least 32")
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    with Image.open(image_path) as source:
        image = source.convert("RGB")
        image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        rgb = np.array(image)
    labels, count = partition(rgb.shape[:2], pieces, seed, roughness)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 104729]))
    order = rng.permutation(count)
    fragments, poses = [], {}
    ids = {}
    for index, region in enumerate(order):
        mask = labels == region
        y, x = np.nonzero(mask)
        x0, y0, x1, y1 = int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1
        patch = rgb[y0:y1, x0:x1].copy()
        patch_mask = mask[y0:y1, x0:x1]
        patch[~patch_mask] = 0
        k = int(rng.integers(4)) if rotations == "quarter" else 0
        name = f"piece_{index:03d}"
        ids[int(region)] = name
        poses[name] = translation(x0, y0) @ inverse(rotation(patch_mask.shape, k))
        fragments.append(Fragment(name, np.rot90(patch, k).copy(), np.rot90(patch_mask, k).copy()))
    # Verify lossless cutting independently from any reconstruction solver.
    restored = np.zeros_like(rgb)
    coverage = np.zeros(rgb.shape[:2], dtype=np.uint16)
    from .common import raster
    for fragment in fragments:
        patch, mask, x, y = raster(fragment, poses[fragment.id])
        region = np.s_[y:y + mask.shape[0], x:x + mask.shape[1]]
        restored[region][mask] = patch[mask]
        coverage[region] += mask
    if not np.array_equal(restored, rgb) or not np.all(coverage == 1):
        raise RuntimeError("Fragment generation failed the pixel reconstruction check")
    adjacency = set()
    for a, b in ((labels[:, :-1], labels[:, 1:]), (labels[:-1, :], labels[1:, :])):
        different = a != b
        for i, j in np.unique(np.column_stack((a[different], b[different])), axis=0):
            adjacency.add(tuple(sorted((ids[int(i)], ids[int(j)]))))
    (output / "fragments").mkdir(parents=True)
    evaluation = output / "evaluation"
    evaluation.mkdir()
    for fragment in fragments:
        Image.fromarray(np.dstack((fragment.rgb, fragment.mask.astype(np.uint8) * 255))).save(
            output / "fragments" / f"{fragment.id}.png")
    image.save(evaluation / "original.png")
    write_json(evaluation / "ground_truth.json", {
        "schema_version": 1, "coordinate_convention": "pixel centers, x right, y down; local_to_page",
        "width": rgb.shape[1], "height": rgb.shape[0],
        "poses": {key: value.tolist() for key, value in poses.items()},
        "adjacency": sorted(adjacency),
    })
    write_json(evaluation / "generation.json", {
        "source": Path(image_path).name,
        "source_sha256": hashlib.sha256(Path(image_path).read_bytes()).hexdigest(),
        "method": "warped_voronoi", "requested_pieces": pieces, "actual_pieces": count,
        "seed": seed, "roughness": roughness, "rotations": rotations, "max_size": max_size,
        "verified_lossless_partition": True,
    })
    contact_sheet(fragments, output / "shuffled.png")
    render(fragments, poses, evaluation / "verified_reconstruction.png")
    return {"requested_pieces": pieces, "actual_pieces": count, "output": str(output)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pieces", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-size", type=int, default=256)
    parser.add_argument("--roughness", type=float, default=0.12)
    parser.add_argument("--rotations", choices=("none", "quarter"), default="quarter")
    args = parser.parse_args()
    result = generate(args.image, args.output, args.pieces, args.seed, args.max_size,
                      args.roughness, args.rotations)
    print(f"Generated {result['actual_pieces']} fragments in {args.output}")


if __name__ == "__main__":
    main()
