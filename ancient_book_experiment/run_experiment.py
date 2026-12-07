"""Evaluate the three existing losses on paired ancient-book scenarios."""

import argparse
import json
from pathlib import Path
import platform
from statistics import mean, median
import sys
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ancient_book_experiment.generate_data import CONDITIONS, PAGES, SHUFFLE_SEED, SIZES
from scripts.generate_strips import split_and_shuffle
from src.evaluation import evaluate_order
from src.greedy import solve
from src.matching_cost import compute_cost_matrix
from supplementary_experiment.run_experiment import write_csv
from supplementary_experiment.seam_loss import (
    GRADIENT_WEIGHT, HUBER_DELTA, NEW_LOSSES, compute_seam_cost_matrix,
)

METHODS = ("ssd", *NEW_LOSSES)
LABELS = ("SSD", "Gradient SSD", "Gradient Huber")
COLORS = ("#4C6087", "#007F78", "#C05D29")
SOLVER_SEED = 42
REPEATS = 3


def load_page(dataset, name, n, condition):
    filename = f"{name}_clean.png" if condition == "clean" else f"{name}_damaged_n{n:02d}.png"
    with Image.open(dataset / filename) as image:
        return np.array(image.convert("RGB"))


def evaluate_instance(dataset, name, n, condition):
    image = load_page(dataset, name, n, condition)
    shuffled, permutation = split_and_shuffle(image, n, SHUFFLE_SEED)
    truth = np.argsort(permutation).tolist()
    if not np.array_equal(np.concatenate([shuffled[i] for i in truth], axis=1), image):
        raise ValueError(f"Ground truth failed to reconstruct {name}, n={n}, {condition}")
    strips = np.stack(shuffled).astype(np.float64)
    rows = []
    for loss in METHODS:
        matrix_times, solve_times, totals = [], [], []
        orders = []
        for _ in range(REPEATS):
            start = perf_counter()
            matrix = (compute_cost_matrix(strips) if loss == "ssd"
                      else compute_seam_cost_matrix(strips, loss))
            split = perf_counter()
            orders.append(solve(matrix, seed=SOLVER_SEED))
            end = perf_counter()
            matrix_times.append(1000 * (split - start))
            solve_times.append(1000 * (end - split))
            totals.append(1000 * (end - start))
        if any(order != orders[0] for order in orders[1:]):
            raise ValueError(f"Non-deterministic results for {name}, n={n}, {condition}, {loss}")
        score = evaluate_order(matrix, orders[0], truth)
        if score["status"] != "ok":
            raise ValueError(score["error"])
        accuracy = score["adjacency_accuracy"]
        rows.append({
            "page": name, "n": n, "condition": condition, "loss": loss,
            "height": image.shape[0], "width": image.shape[1],
            "shuffle_seed": SHUFFLE_SEED, "solver_seed": SOLVER_SEED,
            "order": json.dumps(orders[0]), "correct_order": json.dumps(truth),
            "adjacency_accuracy": accuracy, "correct_edges": round(accuracy * (n - 1)),
            "exact_reconstruction": score["exact_reconstruction"],
            "adjacency_delta_vs_ssd": accuracy - rows[0]["adjacency_accuracy"] if rows else 0.0,
            "matrix_ms": median(matrix_times), "solve_ms": median(solve_times),
            "total_ms": median(totals),
        })
    return rows


def summarize(rows):
    summary = []
    for condition in CONDITIONS:
        for n in SIZES:
            for loss in METHODS:
                group = [r for r in rows if (r["condition"], r["n"], r["loss"]) == (condition, n, loss)]
                count = len(group)
                exact = sum(r["exact_reconstruction"] for r in group)
                deltas = [r["adjacency_delta_vs_ssd"] for r in group]
                summary.append({
                    "condition": condition, "n": n, "loss": loss, "instances": count,
                    "mean_adjacency_accuracy": mean(r["adjacency_accuracy"] for r in group),
                    "exact_count": exact, "exact_reconstruction_rate": exact / count,
                    "mean_adjacency_delta_vs_ssd": mean(deltas),
                    "improved": sum(d > 0 for d in deltas), "tied": sum(d == 0 for d in deltas),
                    "regressed": sum(d < 0 for d in deltas),
                    **{key: median(r[key] for r in group) for key in ("matrix_ms", "solve_ms", "total_ms")},
                })
    return summary


def plot_quality(summary, output):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), layout="constrained")
    for condition, panels in zip(CONDITIONS, axes):
        label = "Original scan" if condition == "clean" else "Simulated damage"
        for ax, (field, metric) in zip(panels, (
            ("mean_adjacency_accuracy", "Directed adjacency accuracy"),
            ("exact_reconstruction_rate", "Exact reconstruction rate"),
        )):
            for index, (loss, loss_label, color) in enumerate(zip(METHODS, LABELS, COLORS)):
                values = [r[field] for r in summary if r["loss"] == loss and r["condition"] == condition]
                bars = ax.bar(np.arange(len(SIZES)) + (index - 1) * 0.26, values,
                              width=0.24, color=color, label=loss_label)
                ax.bar_label(bars, labels=[f"{v:.0%}" for v in values], padding=3, fontsize=8)
            ax.set(title=f"{label} | {metric}", ylim=(0, 1.12), xticks=range(len(SIZES)),
                   xticklabels=SIZES, xlabel="Number of strips")
            ax.set_yticks(np.linspace(0, 1, 6))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(axis="y", alpha=0.22)
            ax.set_axisbelow(True)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=3)
    fig.savefig(output / "quality.png", dpi=155)
    plt.close(fig)


def plot_cases(rows, dataset, output):
    # Prefer a damaged success and a damaged failure so the real scan and simulated damage are visible.
    successes = [r for r in rows if r["exact_reconstruction"]]
    failures = [r for r in rows if not r["exact_reconstruction"]]
    choices = {}
    if successes:
        choices["success"] = max(successes, key=lambda r: (r["condition"] == "damaged", r["n"]))
    if failures:
        choices["failure"] = min(failures, key=lambda r: (r["condition"] != "damaged", r["adjacency_accuracy"]))
    improvements = [r for r in rows if r["condition"] == "damaged" and r["adjacency_delta_vs_ssd"] > 0]
    if improvements:
        choices["changed"] = max(improvements, key=lambda r: r["adjacency_delta_vs_ssd"])

    cases = []
    for kind, picked in choices.items():
        name, n, condition = (picked[key] for key in ("page", "n", "condition"))
        group = [r for r in rows if (r["page"], r["n"], r["condition"]) == (name, n, condition)]
        original = load_page(dataset, name, n, "clean")
        page = load_page(dataset, name, n, condition)
        strips, permutation = split_and_shuffle(page, n, SHUFFLE_SEED)
        truth = np.argsort(permutation).tolist()
        correct_pairs = set(zip(truth, truth[1:]))
        panels = [("Scan before simulated damage", original, []),
                  ("Input in correct order", page, []),
                  ("Shuffled input", np.concatenate(strips, axis=1), [])]
        for label, row in zip(LABELS, group):
            order = json.loads(row["order"])
            wrong = [k for k, pair in enumerate(zip(order, order[1:]), start=1)
                     if pair not in correct_pairs]
            panels.append((f'{label} | {row["adjacency_accuracy"]:.1%}',
                           np.concatenate([strips[i] for i in order], axis=1), wrong))
        fig, axes = plt.subplots(2, 3, figsize=(10.5, 7), layout="constrained")
        fig.suptitle(f"{name} | n = {n} | {condition} | Red lines mark wrong joins")
        for ax, (title, image, wrong) in zip(axes.flat, panels):
            ax.imshow(image)
            for k in wrong:
                ax.axvline(k * (page.shape[1] // n) - 0.5, color="#EC272C", alpha=0.85, lw=0.9)
            ax.set_title(title)
            ax.axis("off")
        filename = f"case_{kind}_{name}_{condition}_n{n}.jpg"
        fig.savefig(output / filename, dpi=140, pil_kwargs={"quality": 92})
        plt.close(fig)
        cases.append({"file": filename, "page": name, "n": n, "condition": condition,
                      "selected_loss": picked["loss"]})
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New results directory")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output directory already exists. Choose a new directory.")
    rows = []
    for name in PAGES:
        for n in SIZES:
            for condition in CONDITIONS:
                rows.extend(evaluate_instance(args.dataset, name, n, condition))
        print(f"Evaluated {name}", flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    summary = summarize(rows)
    write_csv(args.output / "instances.csv", rows)
    write_csv(args.output / "summary.csv", summary)
    plot_quality(summary, args.output)
    cases = plot_cases(rows, args.dataset, args.output)
    manifest = {
        "algorithm": "src.greedy:solve", "rows": len(rows), "cases": cases, "sizes": SIZES,
        "pages": list(PAGES), "conditions": CONDITIONS, "shuffle_seed": SHUFFLE_SEED,
        "solver_seed": SOLVER_SEED, "repeats": REPEATS, "gradient_weight": GRADIENT_WEIGHT,
        "huber_delta": HUBER_DELTA, "python": platform.python_version(), "numpy": np.__version__,
        "matplotlib": matplotlib.__version__, "platform": platform.platform(),
    }
    (args.output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
