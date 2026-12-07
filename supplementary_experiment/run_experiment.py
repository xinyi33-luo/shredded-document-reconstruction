"""Run paired Greedy experiments from existing Kodak strips and SSD records."""

import argparse
import csv
import hashlib
import json
from pathlib import Path, PureWindowsPath
import platform
from statistics import mean, median
import sys
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import PIL
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import evaluate_order
from src.greedy import solve
from src.matching_cost import compute_cost_matrix, load_strips
from supplementary_experiment.seam_loss import (
    GRADIENT_WEIGHT, HUBER_DELTA, NEW_LOSSES, compute_seam_cost_matrix,
)

IMAGES = tuple(f"kodim{i:02d}" for i in (1, 2, 5, 7, 8, 13, 14, 16, 20, 21))
SIZES = (8, 16, 32)
SEED = 42
HISTORY = ROOT / "results/final_benchmark/computer_B"
LOSSES = ("ssd", *NEW_LOSSES)
LABELS = ("SSD", "Gradient SSD", "Gradient Huber")
COLORS = ("#5B6783", "#007F86", "#C76225")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_hash(path, hashes):
    relative = path.relative_to(ROOT).as_posix()
    data = path.read_bytes()
    candidates = [data]
    if path.name == "metadata.json":
        # The generator uses native line endings on each OS.
        lf = data.replace(b"\r\n", b"\n")
        candidates.extend((lf, lf.replace(b"\n", b"\r\n")))
    if not any(hashlib.sha256(item).hexdigest() == hashes[relative] for item in candidates):
        raise ValueError(f"Input differs from historical benchmark: {relative}")


def run_instance(image, n, raw, hashes):
    instance = ROOT / f"data/processed/{image}/n{n:03d}_seed{SEED}"
    meta_path = instance / "metadata.json"
    check_hash(meta_path, hashes)
    truth = read_json(meta_path)["correct_order"]
    strips = load_strips(instance)
    if len(strips) != n or not np.array_equal(np.concatenate(strips[truth], axis=1), raw):
        raise ValueError(f"Strips do not reconstruct the historical RGB input: {instance}")

    history_path = HISTORY / "greedy" / f"{image}_n{n}.json"
    old = read_json(history_path)
    expected = {
        "algorithm": "src.greedy:solve", "solver_seed": SEED, "solver_kwargs": {},
        "status": "ok", "n_strips": n, "source_image": f"{image}.png", "data_seed": SEED,
        "cost_metric": "ssd_boundary_rgb",
    }
    if any(old.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Incompatible SSD baseline: {history_path}")

    rows = []
    for loss in LOSSES:
        start = perf_counter()
        matrix = (compute_cost_matrix(strips) if loss == "ssd"
                  else compute_seam_cost_matrix(strips, loss))
        matrix_ms = (perf_counter() - start) * 1000
        if loss == "ssd":
            order = old["order"]
            solve_ms = None
            source = history_path.relative_to(ROOT).as_posix()
        else:
            start = perf_counter()
            order = solve(matrix, seed=SEED)
            solve_ms = (perf_counter() - start) * 1000
            source = "computed"
        score = evaluate_order(matrix, order, truth)
        metrics = ("adjacency_accuracy", "exact_reconstruction", "total_cost")
        if score["status"] != "ok":
            raise ValueError(f"Invalid {loss} order for {image}, n={n}: {score['error']}")
        if loss == "ssd" and any(score[key] != old[key] for key in metrics):
            raise ValueError(f"Baseline score differs from historical benchmark: {history_path}")
        rows.append({
            "image": image, "n": n, "loss": loss, "algorithm": "src.greedy:solve",
            "data_seed": SEED, "solver_seed": SEED, "order_source": source,
            "order": json.dumps(order), "correct_order": json.dumps(truth),
            **{key: score[key] for key in metrics},
            "truth_cost_same_loss": evaluate_order(matrix, truth, truth)["total_cost"],
            "adjacency_delta_vs_ssd": score["adjacency_accuracy"] - rows[0]["adjacency_accuracy"]
            if rows else 0.0,
            "matrix_ms": matrix_ms, "solve_ms": solve_ms,
        })
    return rows


def summarize(rows, sizes):
    summary = []
    for loss in LOSSES:
        for n in sizes:
            group = [row for row in rows if row["loss"] == loss and row["n"] == n]
            deltas = [row["adjacency_delta_vs_ssd"] for row in group]
            solve_times = [row["solve_ms"] for row in group if row["solve_ms"] is not None]
            exact_count = sum(row["exact_reconstruction"] for row in group)
            summary.append({
                "loss": loss, "n": n, "instances": len(group), "exact_count": exact_count,
                "mean_adjacency_accuracy": mean(row["adjacency_accuracy"] for row in group),
                "exact_reconstruction_rate": exact_count / len(group),
                "mean_adjacency_delta_vs_ssd": mean(deltas),
                "improved": sum(delta > 0 for delta in deltas),
                "tied": sum(delta == 0 for delta in deltas),
                "regressed": sum(delta < 0 for delta in deltas),
                "median_matrix_ms": median(row["matrix_ms"] for row in group),
                "median_solve_ms": median(solve_times) if solve_times else None,
            })
    return summary


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_quality(summary, sizes, output):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, (field, title) in zip(axes, (
        ("mean_adjacency_accuracy", "Mean directed adjacency accuracy"),
        ("exact_reconstruction_rate", "Exact reconstruction rate"),
    )):
        for index, (loss, label, color) in enumerate(zip(LOSSES, LABELS, COLORS)):
            values = [row[field] for row in summary if row["loss"] == loss]
            bars = ax.bar(np.arange(len(sizes)) + (index - 1) * 0.24, values,
                          width=0.23, color=color, label=label)
            ax.bar_label(bars, labels=[f"{v:.1%}" for v in values], padding=3, fontsize=8)
        ax.set(xticks=range(len(sizes)), xticklabels=sizes, xlabel="Number of strips",
               title=title, ylim=(0, 1.12))
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3)
    fig.savefig(output / "quality.png", dpi=160)
    plt.close(fig)


def plot_deltas(rows, images, sizes, output):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.8), layout="constrained")
    lookup = {(r["image"], r["n"], r["loss"]): r["adjacency_delta_vs_ssd"] for r in rows}
    grids = [np.array([[100 * lookup[image, n, loss] for n in sizes] for image in images])
             for loss in NEW_LOSSES]
    limit = max(1, max(np.max(np.abs(grid)) for grid in grids))
    for ax, grid, title in zip(axes, grids, LABELS[1:]):
        heatmap = ax.imshow(grid, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
        for (i, j), value in np.ndenumerate(grid):
            ax.text(j, i, f"{value:+.1f}" if value else "0", ha="center", va="center",
                    fontsize=8, color="white" if abs(value) > 0.6 * limit else "black")
        ax.set(xticks=range(len(sizes)), xticklabels=sizes, xlabel="Number of strips",
               yticks=range(len(images)), yticklabels=images, title=title)
    fig.colorbar(heatmap, ax=axes, label="Accuracy change vs. SSD (pp)")
    fig.savefig(output / "paired_deltas.png", dpi=160)
    plt.close(fig)


def plot_cases(rows, output):
    new = [row for row in rows if row["loss"] != "ssd"]
    gains = [r for r in new if r["adjacency_delta_vs_ssd"] > 0]
    regressions = [r for r in new if r["adjacency_delta_vs_ssd"] < 0]
    failures = [r for r in new if not r["exact_reconstruction"]]
    selected = {}
    if gains:
        selected["improvement"] = max(
            gains, key=lambda r: (r["exact_reconstruction"], r["adjacency_delta_vs_ssd"])
        )
    if not any(r["exact_reconstruction"] for r in selected.values()):
        success = next((r for r in new if r["exact_reconstruction"]), None)
        if success is not None:
            selected["success"] = success
    if regressions:
        selected["regression"] = min(regressions, key=lambda r: r["adjacency_delta_vs_ssd"])
    elif failures:
        selected["failure"] = min(failures, key=lambda r: r["adjacency_accuracy"])
    cases = []
    for name, chosen in selected.items():
        image, n = chosen["image"], chosen["n"]
        group = [r for r in rows if (r["image"], r["n"]) == (image, n)]
        strips = load_strips(ROOT / f"data/processed/{image}/n{n:03d}_seed{SEED}")
        truth = json.loads(chosen["correct_order"])
        truth_pairs = set(zip(truth, truth[1:]))
        fig, axes = plt.subplots(2, 2, figsize=(9, 6.8), layout="constrained")
        fig.suptitle(f"{image}  |  n = {n}  |  Red lines mark wrong joins")
        panels = [("Ground truth", truth)]
        panels.extend((f'{label}  {row["adjacency_accuracy"]:.1%}', json.loads(row["order"]))
                      for label, row in zip(LABELS, group))
        for ax, (label, order) in zip(axes.flat, panels):
            ax.imshow(np.concatenate(strips[order], axis=1).astype(np.uint8))
            for k, pair in enumerate(zip(order, order[1:]), start=1):
                if pair not in truth_pairs:
                    ax.axvline(k * strips.shape[2] - 0.5, color="#FF3535", lw=1, alpha=0.85)
            ax.set_title(label)
            ax.axis("off")
        filename = f"case_{name}_{image}_n{n}.png"
        fig.savefig(output / filename, dpi=150)
        plt.close(fig)
        cases.append({"file": filename, "image": image, "n": n, "selected_loss": chosen["loss"]})
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Run only two n=8 instances")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output directory already exists. Choose a new directory.")
    images = ("kodim01", "kodim07") if args.pilot else IMAGES
    sizes = (8,) if args.pilot else SIZES
    manifest = read_json(HISTORY / "run_manifest.json")
    hashes = {PureWindowsPath(key).as_posix(): value for key, value in manifest["input_sha256"].items()}
    start = perf_counter()
    rows = []
    for image in images:
        path = ROOT / f"data/raw/kodak/{image}.png"
        check_hash(path, hashes)
        with Image.open(path) as picture:
            raw = np.array(picture.convert("RGB"))
        for n in sizes:
            rows.extend(run_instance(image, n, raw, hashes))
        print(f"Verified inputs and evaluated {image}", flush=True)
    experiment_s = perf_counter() - start

    args.output.mkdir(parents=True, exist_ok=False)
    summary = summarize(rows, sizes)
    write_csv(args.output / "instances.csv", rows)
    write_csv(args.output / "summary.csv", summary)
    cases = []
    if not args.pilot:
        plot_quality(summary, sizes, args.output)
        plot_deltas(rows, images, sizes, args.output)
        cases = plot_cases(rows, args.output)
    run = {
        "phase": "pilot" if args.pilot else "formal", "images": images, "sizes": sizes,
        "rows": len(rows), "data_seed": SEED, "solver_seed": SEED,
        "gradient_weight": GRADIENT_WEIGHT, "huber_delta": HUBER_DELTA,
        "historical_commit": manifest["code_commit"],
        "historical_manifest": (HISTORY / "run_manifest.json").relative_to(ROOT).as_posix(),
        "experiment_s_excluding_artifacts": experiment_s, "cases": cases,
        "python": platform.python_version(), "numpy": np.__version__, "pillow": PIL.__version__,
        "matplotlib": matplotlib.__version__, "platform": platform.platform(),
    }
    (args.output / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
