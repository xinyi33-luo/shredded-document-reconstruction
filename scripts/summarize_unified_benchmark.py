"""Merge unified evaluation JSON files into one CSV.

Run from the project root:
    python scripts/summarize_unified_benchmark.py
"""

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "results" / "unified_benchmark"
OUTPUT_FILE = INPUT_DIR / "unified_benchmark.csv"

COLUMNS = [
    "algorithm", "image", "n_strips", "data_seed", "solver_seed",
    "status", "error", "total_cost", "exact_reconstruction",
    "adjacency_accuracy", "solve_time_s", "peak_rss_mib",
    "memory_error", "timeout_s", "order", "source_json",
]


def main():
    paths = sorted(INPUT_DIR.glob("*/*.json"))
    if not paths:
        raise SystemExit(f"No JSON files found under {INPUT_DIR}")

    rows = []
    seen = set()
    for path in paths:
        with path.open("r", encoding="utf-8") as f:
            result = json.load(f)
        algorithm = result.get("algorithm", "")
        image = Path(str(result.get("source_image", ""))).stem
        if not image:
            image = path.stem.split("_n")[0]
        n = result.get("n_strips")
        key = (algorithm, image, n, result.get("data_seed"), result.get("solver_seed"))
        if key in seen:
            raise ValueError(f"Duplicate experiment: {key} ({path})")
        seen.add(key)
        rows.append({
            "algorithm": algorithm,
            "image": image,
            "n_strips": n,
            "data_seed": result.get("data_seed"),
            "solver_seed": result.get("solver_seed"),
            "status": result.get("status"),
            "error": result.get("error"),
            "total_cost": result.get("total_cost"),
            "exact_reconstruction": result.get("exact_reconstruction"),
            "adjacency_accuracy": result.get("adjacency_accuracy"),
            "solve_time_s": result.get("solve_time_s"),
            "peak_rss_mib": result.get("peak_rss_mib"),
            "memory_error": result.get("memory_error"),
            "timeout_s": result.get("timeout_s"),
            "order": json.dumps(result.get("order"), ensure_ascii=False),
            "source_json": path.relative_to(ROOT).as_posix(),
        })

    rows.sort(key=lambda r: (r["algorithm"], r["image"], r["n_strips"]))
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FILE.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    counts = Counter(r["algorithm"] for r in rows)
    failures = [r for r in rows if r["status"] != "ok"]
    print(f"Saved: {OUTPUT_FILE}")
    print(f"Total: {len(rows)}")
    for algorithm, count in sorted(counts.items()):
        print(f"  {algorithm}: {count}")
    print(f"Failed: {len(failures)}")
    for r in failures:
        print(f"  {r['algorithm']} {r['image']} n={r['n_strips']}: {r['status']} / {r['error']}")
    if len(rows) != 100 or counts.get("src.held_karp:solve") != 40 or counts.get("src.local_search:solve") != 60:
        print("WARNING: experiment counts differ from expected DP=40, Local Search=60.")


if __name__ == "__main__":
    main()
