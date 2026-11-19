"""双电脑碎纸片重建实验：验证、汇总、绘图。

在项目根目录运行：
    python scripts/analyze_final_benchmark.py
    python scripts/analyze_final_benchmark.py --root results/final_benchmark
依赖：pandas、numpy、matplotlib。
输入：computer_A/benchmark_detail.csv、computer_B/benchmark_detail.csv。
只读取结果，不重新运行求解器；输出到 root/analysis/。
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

IMAGES = ["kodim01", "kodim02", "kodim05", "kodim07", "kodim08",
          "kodim13", "kodim14", "kodim16", "kodim20", "kodim21"]
SIZES = {"greedy": [6, 8, 12, 16, 24, 32],
         "beam_search": [6, 8, 12, 16, 24, 32],
         "local_search": [6, 8, 12, 16, 24, 32],
         "held_karp": [6, 8, 12, 16]}
LABELS = {"greedy": "Greedy", "beam_search": "Beam Search",
          "local_search": "Local Search", "held_karp": "Held-Karp DP"}
METRICS = ["adjacency_accuracy", "total_cost", "solve_time_s", "peak_rss_mib"]
REQUIRED = ["algorithm", "image", "n_strips", "status", "solver_seed",
            "solver_kwargs", "order", "exact_reconstruction", *METRICS]
KEY = ["algorithm", "image", "n_strips"]


def parse_jsonlike(value):
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        return ast.literal_eval(value)


def fail(message):
    raise ValueError(message)


def load_one(root: Path, computer: str) -> pd.DataFrame:
    path = root / computer / "benchmark_detail.csv"
    if not path.is_file():
        fail(f"找不到文件：{path}")
    df = pd.read_csv(path, encoding="utf-8-sig")
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        fail(f"{path} 缺少字段：{sorted(missing)}")
    if len(df) != 220:
        fail(f"{computer} 应有 220 行，实际 {len(df)} 行")
    if df[REQUIRED].isna().any().any():
        fail(f"{computer} 有必需字段为空")
    if df.duplicated(KEY).any():
        fail(f"{computer} 存在重复实例：\n{df.loc[df.duplicated(KEY, keep=False), KEY]}")
    expected = {(alg, img, n) for alg, sizes in SIZES.items()
                for img in IMAGES for n in sizes}
    actual = set(map(tuple, df[KEY].itertuples(index=False, name=None)))
    if actual != expected:
        fail(f"{computer} 实例集合不符；缺失 {sorted(expected-actual)[:8]}；多出 {sorted(actual-expected)[:8]}")
    if not df["status"].eq("ok").all():
        fail(f"{computer} 存在失败记录")
    if not df["solver_seed"].eq(42).all():
        fail(f"{computer} 求解种子并非全部为 42")
    if "data_seed" in df.columns and not df["data_seed"].eq(42).all():
        fail(f"{computer} 数据种子并非全部为 42")
    for metric in METRICS:
        df[metric] = pd.to_numeric(df[metric], errors="coerce")
        if not np.isfinite(df[metric].to_numpy(dtype=float)).all():
            fail(f"{computer} 的 {metric} 有非法数值")
    if not df["adjacency_accuracy"].between(0, 1).all():
        fail(f"{computer} 相邻准确率不在 [0,1]")
    if (df[["total_cost", "solve_time_s", "peak_rss_mib"]] < 0).any().any():
        fail(f"{computer} 代价、时间或内存有负数")
    exact = df["exact_reconstruction"].astype(str).str.lower().map(
        {"1": 1, "0": 0, "true": 1, "false": 0})
    if exact.isna().any():
        fail(f"{computer} exact_reconstruction 不是布尔值")
    df["exact_reconstruction"] = exact.astype(int)
    orders, kwargs = [], []
    for row in df.itertuples(index=False):
        order = parse_jsonlike(row.order)
        params = parse_jsonlike(row.solver_kwargs)
        if not isinstance(order, list) or any(type(x) is not int for x in order) or sorted(order) != list(range(int(row.n_strips))):
            fail(f"{computer}: {row.algorithm}/{row.image}/n={row.n_strips} 的排列无效")
        if not isinstance(params, dict):
            fail(f"{computer}: solver_kwargs 不是字典")
        orders.append(json.dumps(order, separators=(",", ":")))
        kwargs.append(json.dumps(params, sort_keys=True, separators=(",", ":")))
    df["order"] = orders
    df["solver_kwargs"] = kwargs
    df["computer"] = computer
    return df


def verify(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    cols = KEY + ["order", "adjacency_accuracy", "exact_reconstruction", "total_cost",
                  "solver_seed", "solver_kwargs"]
    paired = a[cols].merge(b[cols], on=KEY, suffixes=("_A", "_B"), validate="one_to_one")
    issues = []
    for row in paired.itertuples(index=False):
        record = dict(zip(paired.columns, row))
        for field in ["order", "exact_reconstruction", "solver_seed", "solver_kwargs"]:
            if record[field + "_A"] != record[field + "_B"]:
                issues.append({**{k: record[k] for k in KEY}, "field": field,
                               "value_A": record[field + "_A"], "value_B": record[field + "_B"]})
        for field in ["adjacency_accuracy", "total_cost"]:
            va, vb = record[field + "_A"], record[field + "_B"]
            if not np.isclose(va, vb, rtol=0, atol=1e-10):
                issues.append({**{k: record[k] for k in KEY}, "field": field,
                               "value_A": va, "value_B": vb})
    return pd.DataFrame(issues, columns=KEY + ["field", "value_A", "value_B"])


def summarize_quality(a: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # 质量仅采用 A 的 220 个不同实例，避免同一图像双计数。
    dp = a[a.algorithm == "held_karp"][KEY[1:] + ["total_cost"]].rename(
        columns={"total_cost": "dp_cost"})
    data = a.merge(dp, on=["image", "n_strips"], how="left", validate="many_to_one")
    data["gap_to_dp_pct"] = np.where(
        data["dp_cost"].notna() & (data["dp_cost"] > 0),
        100 * (data["total_cost"] - data["dp_cost"]) / data["dp_cost"], np.nan)
    bad = data[data["gap_to_dp_pct"] < -1e-8]
    if not bad.empty:
        fail(f"发现代价低于 DP 全局最优值的实例：\n{bad[KEY + ['gap_to_dp_pct']]}")
    summary = data.groupby(["algorithm", "n_strips"], sort=False).agg(
        n_instances=("image", "size"),
        exact_count=("exact_reconstruction", "sum"),
        exact_rate=("exact_reconstruction", "mean"),
        adjacency_mean=("adjacency_accuracy", "mean"),
        adjacency_std=("adjacency_accuracy", lambda s: s.std(ddof=0)),
        ssd_mean=("total_cost", "mean"),
        ssd_std=("total_cost", lambda s: s.std(ddof=0)),
        gap_to_dp_pct_mean=("gap_to_dp_pct", "mean"),
        gap_to_dp_pct_std=("gap_to_dp_pct", lambda s: s.std(ddof=0)),
    ).reset_index()
    return data, summary


def summarize_performance(combined: pd.DataFrame) -> pd.DataFrame:
    return combined.groupby(["computer", "algorithm", "n_strips"], sort=False).agg(
        n_instances=("image", "size"),
        time_mean_s=("solve_time_s", "mean"),
        time_median_s=("solve_time_s", "median"),
        time_std_s=("solve_time_s", lambda s: s.std(ddof=0)),
        memory_mean_mib=("peak_rss_mib", "mean"),
        memory_median_mib=("peak_rss_mib", "median"),
        memory_std_mib=("peak_rss_mib", lambda s: s.std(ddof=0)),
    ).reset_index()


def configure_plot():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 130,
                         "savefig.dpi": 200})


def plot_quality(summary: pd.DataFrame, field: str, ylabel: str, title: str,
                 path: Path, scale=1, percent=False, ylim=None):
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for alg in SIZES:
        d = summary[summary.algorithm == alg].sort_values("n_strips")
        ax.plot(d.n_strips, d[field] * scale, marker="o", linewidth=2,
                label=LABELS[alg])
    ax.set(xlabel="Number of strips (n)", ylabel=ylabel, title=title)
    ax.set_xticks([6, 8, 12, 16, 24, 32])
    if ylim is not None:
        ax.set_ylim(*ylim)
        ax.set_yticks(np.arange(ylim[0], ylim[1] + 1, 5))
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_gap(summary: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ns = np.array([6, 8, 12, 16])
    algs = ["greedy", "beam_search", "local_search"]
    width = .23
    for j, alg in enumerate(algs):
        d = summary[summary.algorithm == alg].set_index("n_strips")
        vals = [d.loc[n, "gap_to_dp_pct_mean"] for n in ns]
        ax.bar(np.arange(4) + (j-1)*width, vals, width=width, label=LABELS[alg])
    ax.set_xticks(range(4), ns)
    ax.set(xlabel="Number of strips (n)", ylabel="Mean per-image gap to DP (%)",
           title="SSD optimality gap (n <= 16)")
    ax.grid(axis="y", alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_performance(summary: pd.DataFrame, field: str, ylabel: str,
                     title: str, path: Path, log=False):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, computer in zip(axes, ["computer_A", "computer_B"]):
        for alg in SIZES:
            d = summary[(summary.computer == computer) & (summary.algorithm == alg)].sort_values("n_strips")
            ax.plot(d.n_strips, d[field], marker="o", linewidth=1.8,
                    label=LABELS[alg])
        ax.set(title=computer.replace("computer_", "Computer "),
               xlabel="Number of strips (n)")
        ax.set_xticks([6, 8, 12, 16, 24, 32])
        ax.grid(alpha=.25)
        if log:
            ax.set_yscale("log")
    axes[0].set_ylabel(ylabel)
    axes[1].legend(loc="best", fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/final_benchmark"))
    args = parser.parse_args()
    root = args.root
    a, b = load_one(root, "computer_A"), load_one(root, "computer_B")
    differences = verify(a, b)
    if not differences.empty:
        # 不在不一致的基础上生成误导性的最终图表。
        out = root / "analysis"
        out.mkdir(parents=True, exist_ok=True)
        differences.to_csv(out / "reproducibility_mismatches.csv", index=False, encoding="utf-8-sig")
        fail(f"两台电脑发现 {len(differences)} 项差异；详见 {out / 'reproducibility_mismatches.csv'}")
    quality_detail, quality = summarize_quality(a)
    combined = pd.concat([a, b], ignore_index=True)
    perf = summarize_performance(combined)
    out = root / "analysis"
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out / "combined_detail.csv", index=False, encoding="utf-8-sig")
    quality_detail.to_csv(out / "quality_detail_with_dp_gap.csv", index=False, encoding="utf-8-sig")
    quality.to_csv(out / "algorithm_summary.csv", index=False, encoding="utf-8-sig")
    perf.to_csv(out / "performance_summary.csv", index=False, encoding="utf-8-sig")
    check = {"computer_A_rows": len(a), "computer_B_rows": len(b),
             "paired_instances": 220, "matching_instances": 220,
             "mismatch_count": 0,
             "compared_fields": ["order", "adjacency_accuracy", "exact_reconstruction",
                                 "total_cost", "solver_seed", "solver_kwargs"],
             "note": "Time and memory are recorded separately, not required to match."}
    (out / "reproducibility_check.json").write_text(
        json.dumps(check, ensure_ascii=False, indent=2), encoding="utf-8")
    configure_plot()
    plot_quality(
    quality, "adjacency_mean", "Mean adjacency accuracy (%)",
    "Reconstruction adjacency accuracy",
    figs / "01_adjacency_accuracy.png",
    scale=100, percent=True, ylim=(80, 100))
    plot_quality(
    quality, "exact_rate", "Exact reconstruction rate (%)",
    "Exact reconstruction rate",
    figs / "02_exact_reconstruction.png",
    scale=100, percent=True, ylim=(0, 30))
    plot_quality(quality, "ssd_mean", "Mean total SSD (millions)",
                 "SSD objective by algorithm", figs / "03_mean_ssd_cost.png", 1e-6)
    plot_gap(quality, figs / "04_gap_to_dp.png")
    plot_performance(perf, "time_mean_s", "Mean solve time (s, log scale)",
                     "Solve time by computer", figs / "05_solve_time.png", log=True)
    plot_performance(perf, "memory_mean_mib", "Mean peak worker RSS (MiB)",
                     "Peak memory by computer", figs / "06_peak_memory.png")
    print("跨电脑一致性：220/220 组通过（排列、准确率、完全恢复、SSD、种子和参数）")
    print(f"明细：{len(combined)} 行；质量汇总：{len(quality)} 行；性能汇总：{len(perf)} 行")
    print(f"已生成 6 张图：{figs}")
    print(f"完整输出目录：{out}")


if __name__ == "__main__":
    main()
