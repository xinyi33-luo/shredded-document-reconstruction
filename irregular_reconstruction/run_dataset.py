"""Batch generation and reconstruction for the four ancient-book scans."""

import argparse
import csv
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "irregular_reconstruction"

from .common import write_json
from .generate_fragments import generate
from .run_experiment import DEFAULT_CONFIG, read_config, run


ROOT = Path(__file__).resolve().parents[1]
PAGES = ("jiaxu.jpg", "bencao.png", "chengjia.png", "diamond.jpg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir", type=Path, default=ROOT / "ancient_book_experiment" / "raw")
    parser.add_argument("--dataset-output", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pieces", type=int, nargs="+", default=[8])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--max-size", type=int, default=256)
    parser.add_argument("--roughness", type=float, default=0.12)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--rotations", choices=("none", "quarter"))
    args = parser.parse_args()
    config = read_config(args.config)
    if args.rotations is not None:
        config["rotations"] = args.rotations
    dataset_root, result_root = args.dataset_output.resolve(), args.output.resolve()
    if dataset_root == result_root or dataset_root in result_root.parents or result_root in dataset_root.parents:
        parser.error("Dataset and result directories must be separate, non-nested paths")
    if dataset_root.exists() or result_root.exists():
        parser.error("Both output directories must be new")
    if any(n < 2 for n in args.pieces) or any(seed < 0 for seed in args.seeds):
        parser.error("pieces must be >= 2 and seeds must be >= 0")
    if len(set(args.pieces)) != len(args.pieces) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Duplicate piece counts or seeds would overwrite instances")
    for filename in PAGES:
        if not (args.images_dir / filename).is_file():
            parser.error(f"Missing input: {args.images_dir / filename}")
    dataset_root.mkdir(parents=True)
    result_root.mkdir(parents=True)
    write_json(result_root / "batch.json", {
        "pages": list(PAGES), "pieces": args.pieces, "seeds": args.seeds,
        "max_size": args.max_size, "roughness": args.roughness, "solver": config,
    })
    rows = []
    for filename in PAGES:
        for n in args.pieces:
            for seed in args.seeds:
                name = f"{Path(filename).stem}_n{n:03d}_seed{seed}"
                data, output = dataset_root / name, result_root / name
                print(f"\n{name}", flush=True)
                generated = generate(args.images_dir / filename, data, n, seed,
                                     args.max_size, args.roughness, config["rotations"])
                status = run(data / "fragments", output, config, data / "evaluation" / "ground_truth.json")
                metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
                timing = json.loads((output / "run.json").read_text(encoding="utf-8"))
                rows.append({"instance": name, "page": Path(filename).stem, "seed": seed,
                             "requested_pieces": n, "actual_pieces": generated["actual_pieces"],
                             "status": status["status"],
                             **{key: metrics[key] for key in (
                                 "placed_fraction", "exact_pose_fraction", "exact_reconstruction",
                                 "area_weighted_mask_recall", "pixel_correspondence_accuracy",
                                 "adjacency_precision", "adjacency_recall")},
                             "matching_seconds": timing["matching_seconds"],
                             "assembly_seconds": timing["assembly_seconds"]})
                with (result_root / "summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
    print(f"Completed {len(rows)} instances: {result_root / 'summary.csv'}")


if __name__ == "__main__":
    main()
