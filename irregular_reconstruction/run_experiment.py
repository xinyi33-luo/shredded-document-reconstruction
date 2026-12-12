"""Reconstruct RGBA fragments on CPU. Ground truth is optional and evaluation-only."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "irregular_reconstruction"

import numpy as np
import PIL
import scipy

from .assembly import assemble
from .common import contact_sheet, load_fragments, render, write_json
from .matching import compute_matches


DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "default.json"


def read_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    fields = {"rotations", "top_k", "min_contact", "color_weight", "beam_width", "expansion_limit"}
    if set(config) != fields:
        raise ValueError(f"Config must have exactly these keys: {sorted(fields)}")
    if config["rotations"] not in ("none", "quarter"):
        raise ValueError("rotations must be none or quarter")
    for name in ("top_k", "min_contact", "beam_width", "expansion_limit"):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not isinstance(config["color_weight"], (int, float)) or not np.isfinite(config["color_weight"]) or config["color_weight"] < 0:
        raise ValueError("color_weight must be finite and nonnegative")
    return config


def run(fragments, output, config, evaluate_with=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    pieces = load_fragments(fragments)
    output.mkdir(parents=True)
    write_json(output / "config.json", config)
    contact_sheet(pieces, output / "input_fragments.png")
    start = perf_counter()
    matches = compute_matches(
        pieces, rotations=config["rotations"], top_k=config["top_k"],
        min_contact=config["min_contact"], color_weight=config["color_weight"],
        progress=lambda done, total: print(f"Matching {done}/{total}", flush=True),
    )
    matching_seconds = perf_counter() - start
    write_json(output / "pairwise_matches.json", [match.to_dict() for match in matches])
    start = perf_counter()
    poses, status = assemble(
        pieces, matches, beam_width=config["beam_width"], expansion_limit=config["expansion_limit"],
        color_weight=config["color_weight"], min_contact=config["min_contact"],
        progress=lambda done, total, score: print(f"Assembly {done}/{total}, score={score:.3f}", flush=True),
    )
    assembly_seconds = perf_counter() - start
    write_json(output / "poses.json", {
        "schema_version": 1, "coordinate_convention": "pixel centers, x right, y down; local_to_world",
        "poses": {key: value.tolist() for key, value in poses.items()}, **status,
    })
    canvas = render(pieces, poses, output / "reconstruction.png")
    module_dir = Path(__file__).resolve().parent
    write_json(output / "run.json", {
        "method": "fft_boundary_matching_beam_assembly_v1", "config": config,
        "matching_seconds": matching_seconds, "assembly_seconds": assembly_seconds,
        "candidate_count": len(matches), "status": status, "canvas": canvas,
        "python": platform.python_version(), "numpy": np.__version__, "pillow": PIL.__version__,
        "scipy": scipy.__version__, "platform": platform.platform(),
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(module_dir.glob("*.py"))},
        "input_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(fragments).glob("*.png"))},
        "ground_truth_used_for_solving": False,
    })
    # This is deliberately after the prediction and timing have been written.
    if evaluate_with is not None:
        from .evaluation import evaluate
        truth = json.loads(Path(evaluate_with).read_text(encoding="utf-8"))
        metrics, aligned = evaluate(pieces, poses, truth)
        write_json(output / "metrics.json", metrics)
        render(pieces, aligned, output / "aligned_reconstruction.png")
        print(f"Exact poses: {metrics['exact_pose_fraction']:.1%}; mask recall: {metrics['area_weighted_mask_recall']:.1%}")
    print(f"{status['status']}: {len(poses)}/{len(pieces)} pieces placed. Output: {output}")
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fragments", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--rotations", choices=("none", "quarter"))
    parser.add_argument("--evaluate-with", type=Path, help="Optional ground_truth.json, read only after solving")
    args = parser.parse_args()
    config = read_config(args.config)
    if args.rotations is not None:
        config["rotations"] = args.rotations
    run(args.fragments, args.output, config, args.evaluate_with)


if __name__ == "__main__":
    main()
