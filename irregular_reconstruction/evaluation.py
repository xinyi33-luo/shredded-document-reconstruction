"""Ground-truth evaluation, isolated from matching and assembly."""

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "irregular_reconstruction"

import numpy as np

from .common import inverse, load_fragments, raster, render, rotation_index, write_json
from .matching import intersections, placement_stats


def mask_intersection(a, b):
    views = intersections(a, b)
    return int((views[1] & views[3]).sum()) if views else 0


def evaluate(pieces, poses, truth):
    expected = set(truth["poses"])
    if expected != {piece.id for piece in pieces} or not set(poses) <= expected:
        raise ValueError("Fragment IDs, predictions and ground truth do not agree")
    if not poses:
        raise ValueError("No predicted poses to evaluate")
    target = {key: np.asarray(value, dtype=np.int64) for key, value in truth["poses"].items()}
    by_id = {piece.id: piece for piece in pieces}
    true_layers = {key: raster(by_id[key], pose) for key, pose in target.items()}
    total_area = sum(int(piece.mask.sum()) for piece in pieces)
    # Gauge alignment: try each placed fragment as a rigid anchor, then choose
    # maximum identity-aware mask overlap. Ground truth is used ONLY here.
    best = None
    for anchor in sorted(poses):
        gauge = target[anchor] @ inverse(poses[anchor])
        aligned = {key: gauge @ pose for key, pose in poses.items()}
        layers = {key: raster(by_id[key], pose) for key, pose in aligned.items()}
        area = sum(mask_intersection(layers[key], true_layers[key]) for key in layers)
        exact = sum(np.array_equal(aligned[key], target[key]) for key in aligned)
        rank = (area, exact)
        if best is None or rank > best[0]:
            best = (rank, aligned, layers, gauge, anchor)
    _, aligned, layers, gauge, anchor = best
    per_piece, centroid_errors, angle_errors = [], [], []
    correspondence_count = 0
    for piece in pieces:
        if piece.id not in aligned:
            per_piece.append({"id": piece.id, "placed": False, "mask_recall": 0.0})
            continue
        predicted, actual = aligned[piece.id], target[piece.id]
        yy, xx = np.nonzero(piece.mask)
        points = np.column_stack((xx, yy, np.ones(len(xx), dtype=int)))
        offsets = points @ (predicted - actual).T
        correspondence_count += int(np.all(offsets[:, :2] == 0, axis=1).sum())
        centroid_error = float(np.linalg.norm(offsets[:, :2].mean(axis=0)))
        delta = (rotation_index(predicted) - rotation_index(actual)) % 4
        angle_error = min(delta, 4 - delta) * 90
        centroid_errors.append(centroid_error)
        angle_errors.append(angle_error)
        per_piece.append({"id": piece.id, "placed": True,
                          "mask_recall": mask_intersection(layers[piece.id], true_layers[piece.id]) / len(xx),
                          "centroid_error_pixels": centroid_error, "angle_error_degrees": angle_error,
                          "exact_pose": bool(np.array_equal(predicted, actual))})
    adjacency = set()
    names = sorted(layers)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            if placement_stats(layers[first], layers[second], 0)[1] > 0:
                adjacency.add((first, second))
    true_adjacency = {tuple(sorted(pair)) for pair in truth["adjacency"]}
    correct_edges = len(adjacency & true_adjacency)
    return {
        "placed_fraction": len(poses) / len(pieces),
        "area_weighted_mask_recall": best[0][0] / total_area,
        "pixel_correspondence_accuracy": correspondence_count / total_area,
        "exact_pose_fraction": best[0][1] / len(pieces),
        "exact_reconstruction": best[0][1] == len(pieces),
        "centroid_rmse_pixels_placed_only": float(np.sqrt(np.mean(np.square(centroid_errors)))),
        "mean_angle_error_degrees_placed_only": float(np.mean(angle_errors)),
        "adjacency_precision": correct_edges / len(adjacency) if adjacency else 0.0,
        "adjacency_recall": correct_edges / len(true_adjacency) if true_adjacency else 0.0,
        "alignment": "best mask-overlap anchor among placed fragments; global quarter turn and translation",
        "alignment_anchor": anchor, "predicted_to_page": gauge.tolist(), "per_piece": per_piece,
    }, aligned


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fragments", required=True, type=Path)
    parser.add_argument("--prediction", required=True, type=Path)
    parser.add_argument("--ground-truth", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New evaluation directory")
    args = parser.parse_args()
    pieces = load_fragments(args.fragments)
    raw = json.loads(args.prediction.read_text(encoding="utf-8"))
    poses = {key: np.asarray(value, dtype=np.int64) for key, value in raw["poses"].items()}
    truth = json.loads(args.ground_truth.read_text(encoding="utf-8"))
    metrics, aligned = evaluate(pieces, poses, truth)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "metrics.json", metrics)
    render(pieces, aligned, args.output / "aligned_reconstruction.png")
    print(json.dumps({key: metrics[key] for key in ("placed_fraction", "exact_pose_fraction",
                                                  "area_weighted_mask_recall", "exact_reconstruction")}, indent=2))


if __name__ == "__main__":
    main()
