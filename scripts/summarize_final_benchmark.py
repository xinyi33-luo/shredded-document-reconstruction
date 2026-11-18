import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ALGORITHMS = {
    "greedy": [6, 8, 12, 16, 24, 32],
    "beam_search": [6, 8, 12, 16, 24, 32],
    "local_search": [6, 8, 12, 16, 24, 32],
    "held_karp": [6, 8, 12, 16],
}

IMAGES = [
    "kodim01", "kodim02", "kodim05", "kodim07",
    "kodim08", "kodim13", "kodim14", "kodim16",
    "kodim20", "kodim21",
]

METRICS = [
    "adjacency_accuracy",
    "total_cost",
    "solve_time_s",
    "peak_rss_mib",
]


def write_csv(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        default="results/final_benchmark/computer_A",
        help="Folder containing the four algorithm directories",
    )
    args = parser.parse_args()

    root = Path(args.root)
    if not root.is_dir():
        raise FileNotFoundError(root)

    details = []
    errors = []

    for algorithm, sizes in ALGORITHMS.items():
        for image in IMAGES:
            for n in sizes:
                path = root / algorithm / f"{image}_n{n}.json"

                if not path.is_file():
                    errors.append(f"Missing: {path}")
                    continue

                try:
                    with path.open(encoding="utf-8") as f:
                        result = json.load(f)

                    if result.get("status") != "ok":
                        raise ValueError(
                            f"status={result.get('status')}"
                        )

                    if result.get("n_strips") != n:
                        raise ValueError("Incorrect n_strips")

                    if result.get("algorithm") != (
                        f"src.{algorithm}:solve"
                    ):
                        raise ValueError("Incorrect algorithm")

                    if result.get("source_image") != f"{image}.png":
                        raise ValueError("Incorrect source_image")

                    if result.get("data_seed") != 42:
                        raise ValueError("Incorrect data_seed")

                    if result.get("solver_seed") != 42:
                        raise ValueError("Incorrect solver_seed")

                    order = result.get("order")
                    if (
                        not isinstance(order, list)
                        or sorted(order) != list(range(n))
                    ):
                        raise ValueError("Invalid order")

                    row = {
                        "algorithm": algorithm,
                        "image": image,
                        "n_strips": n,
                        "status": "ok",
                        "solver_seed": result["solver_seed"],
                        "solver_kwargs": json.dumps(
                            result.get("solver_kwargs", {}),
                            sort_keys=True,
                        ),
                        "exact_reconstruction": int(
                            result["exact_reconstruction"]
                        ),
                        "order": json.dumps(order),
                        "source_json": str(path),
                    }

                    for metric in METRICS:
                        value = result.get(metric)
                        if (
                            value is None
                            or not isinstance(value, (int, float))
                            or not math.isfinite(value)
                        ):
                            raise ValueError(f"Invalid {metric}")
                        row[metric] = value

                    if not 0 <= row["adjacency_accuracy"] <= 1:
                        raise ValueError("Invalid adjacency accuracy")

                    details.append(row)

                except (OSError, ValueError, KeyError, TypeError,
                        json.JSONDecodeError) as exc:
                    errors.append(f"{path}: {exc}")

    if errors:
        print("Validation failed:")
        for error in errors:
            print("  ", error)
        raise SystemExit(1)

    groups = defaultdict(list)
    for row in details:
        groups[(row["algorithm"], row["n_strips"])].append(row)

    summaries = []

    for algorithm, sizes in ALGORITHMS.items():
        for n in sizes:
            rows = groups[(algorithm, n)]

            if len(rows) != len(IMAGES):
                raise ValueError(
                    f"{algorithm}, n={n}: expected 10 rows"
                )

            summary = {
                "algorithm": algorithm,
                "n_strips": n,
                "n_instances": len(rows),
                "n_success": len(rows),
                "exact_count": sum(
                    r["exact_reconstruction"] for r in rows
                ),
                "exact_rate": statistics.mean(
                    r["exact_reconstruction"] for r in rows
                ),
            }

            for metric in METRICS:
                values = [r[metric] for r in rows]
                summary[f"{metric}_mean"] = statistics.mean(values)
                summary[f"{metric}_std"] = statistics.pstdev(values)
                summary[f"{metric}_min"] = min(values)
                summary[f"{metric}_max"] = max(values)

            summaries.append(summary)

    detail_columns = [
        "algorithm", "image", "n_strips", "status",
        "solver_seed", "solver_kwargs", "order",
        "exact_reconstruction", *METRICS, "source_json",
    ]

    summary_columns = [
        "algorithm", "n_strips", "n_instances",
        "n_success", "exact_count", "exact_rate",
    ]
    for metric in METRICS:
        summary_columns.extend([
            f"{metric}_mean",
            f"{metric}_std",
            f"{metric}_min",
            f"{metric}_max",
        ])

    detail_path = root / "benchmark_detail.csv"
    summary_path = root / "benchmark_summary.csv"

    write_csv(detail_path, details, detail_columns)
    write_csv(summary_path, summaries, summary_columns)

    print(f"Detail: {detail_path} ({len(details)} rows)")
    print(f"Summary: {summary_path} ({len(summaries)} rows)")
    print("All experiments validated successfully.")


if __name__ == "__main__":
    main()
