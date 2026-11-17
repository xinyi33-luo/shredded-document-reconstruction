
from pathlib import Path
import argparse
import csv
import json
import statistics
import sys
import time

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

sys.path.insert(0, str(SRC_DIR))

from matching_cost import load_strips, compute_cost_matrix
from held_karp import evaluate_order
from local_search import local_search, total_cost


IMAGES = [
    "kodim01", "kodim02", "kodim05", "kodim07",
    "kodim08", "kodim13", "kodim14", "kodim16",
    "kodim20", "kodim21"
]

DEFAULT_N = [6, 8, 12, 16, 24, 32]
METHODS = ["swap", "insertion"]

FIELDNAMES = [
    "image",
    "n",
    "seed",
    "method",
    "restarts",
    "best_cost",
    "mean_cost",
    "std_cost",
    "min_cost",
    "max_cost",
    "best_restart",
    "best_order",
    "exact_match",
    "adjacency_accuracy",
    "dp_optimal_cost",
    "optimality_gap_percent",
    "mean_iterations",
    "total_iterations",
    "total_time_seconds",
    "mean_time_seconds",
    "all_costs",
]


def load_dp_results(path):
    """
    读取此前的 DP 实验结果。

    以 (image, n, seed) 为键，保存全局最优代价。
    """
    dp_results = {}

    if not path.exists():
        print(f"提示：未找到 DP 结果文件：{path}")
        print("本次实验将不计算最优性差距。")
        return dp_results

    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            key = (
                row["image"],
                int(row["n"]),
                int(row["seed"])
            )
            dp_results[key] = float(row["optimal_cost"])

    return dp_results


def benchmark_instance(
    C,
    metadata,
    image,
    n,
    seed,
    method,
    restarts,
    dp_results,
):
    """
    对一个实例、一种邻域操作执行多次随机初始化。

    所有随机初始化使用同一个随机数生成器，
    确保结果可复现。

    不同邻域操作在相同 seed 下，
    将得到相同的初始排列序列。
    """
    rng = np.random.default_rng(seed)

    costs = []
    times = []
    iterations_list = []
    orders = []

    for restart in range(restarts):

        initial_order = rng.permutation(n).tolist()
        initial_cost = total_cost(initial_order, C)

        start = time.perf_counter()

        order, cost, iterations = local_search(
            C,
            initial_order,
            method=method
        )

        elapsed = time.perf_counter() - start

        # 检查排列合法性
        if sorted(order) != list(range(n)):
            raise AssertionError("局部搜索返回非法排列")

        # 检查目标函数一致性
        if not np.isclose(cost, total_cost(order, C)):
            raise AssertionError("局部搜索代价计算不一致")

        # 局部搜索不应使初始解变差
        if cost > initial_cost + 1e-8:
            raise AssertionError("局部搜索使目标函数变差")

        costs.append(float(cost))
        times.append(elapsed)
        iterations_list.append(iterations)
        orders.append(order)

    # 最佳结果：相同代价时保留最先出现的排列
    best_index = int(np.argmin(costs))
    best_order = orders[best_index]
    best_cost = costs[best_index]

    exact_match, adjacency_accuracy = evaluate_order(
        best_order, metadata
    )

    # 查询 DP 全局最优代价
    dp_cost = dp_results.get((image, n, seed))

    if dp_cost is None:
        gap = None
    elif dp_cost > 0:
        gap = (best_cost - dp_cost) / dp_cost * 100
        if gap < -1e-7:
            raise AssertionError(
                "局部搜索代价低于 DP 全局最优代价，"
                "请检查实例和算法"
            )
    else:
        gap = 0.0 if np.isclose(best_cost, dp_cost) else None

    return {
        "image": image,
        "n": n,
        "seed": seed,
        "method": method,
        "restarts": restarts,
        "best_cost": int(round(best_cost)),
        "mean_cost": statistics.mean(costs),
        "std_cost": statistics.stdev(costs) if restarts > 1 else 0.0,
        "min_cost": int(round(min(costs))),
        "max_cost": int(round(max(costs))),
        "best_restart": best_index,
        "best_order": json.dumps(best_order),
        "exact_match": exact_match,
        "adjacency_accuracy": adjacency_accuracy,
        "dp_optimal_cost": dp_cost,
        "optimality_gap_percent": gap,
        "mean_iterations": statistics.mean(iterations_list),
        "total_iterations": sum(iterations_list),
        "total_time_seconds": sum(times),
        "mean_time_seconds": statistics.mean(times),
        "all_costs": json.dumps(costs),
    }


def save_results(results, output_path):
    """保存实验结果为 CSV。"""

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(results)


def main():

    parser = argparse.ArgumentParser(
        description="Benchmark Swap and Insertion local search"
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help="测试全部 Kodak 图片"
    )

    parser.add_argument(
        "--image",
        default="kodim07",
        choices=IMAGES
    )

    parser.add_argument(
        "--n",
        type=int,
        nargs="+",
        default=DEFAULT_N
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--restarts",
        type=int,
        default=10
    )

    parser.add_argument(
        "--methods",
        nargs="+",
        choices=METHODS,
        default=METHODS
    )

    args = parser.parse_args()

    if args.restarts < 1:
        parser.error("--restarts 必须大于等于 1")

    if any(n < 2 for n in args.n):
        parser.error("纸条数量必须至少为 2")

    images = IMAGES if args.all else [args.image]

    dp_results = load_dp_results(
        RESULTS_DIR / "dp_benchmark.csv"
    )

    if args.all:
        output_path = RESULTS_DIR / "local_search_benchmark.csv"
    else:
        output_path = (
            RESULTS_DIR
            / f"local_search_benchmark_{args.image}.csv"
        )

    results = []

    total = len(images) * len(args.n) * len(args.methods)
    counter = 0

    print("=" * 70)
    print("Local Search 批量性能实验")
    print(f"图片数量：{len(images)}")
    print(f"纸条规模：{args.n}")
    print(f"邻域操作：{args.methods}")
    print(f"每组随机初始化次数：{args.restarts}")
    print(f"实验配置数量：{total}")
    print("=" * 70)

    # 先按图片、规模遍历，避免对同一实例重复计算 SSD
    for image in images:
        for n in args.n:

            instance_dir = (
                DATA_DIR
                / image
                / f"n{n:03d}_seed{args.seed}"
            )

            if not instance_dir.exists():
                raise FileNotFoundError(
                    f"找不到实验数据：{instance_dir}\n"
                    "请先使用 generate_strips.py 生成该实例。"
                )

            strips = load_strips(instance_dir)
            C = compute_cost_matrix(strips)

            if C.shape != (n, n):
                raise ValueError(
                    f"{image}, n={n} 的代价矩阵维度错误"
                )

            metadata_path = instance_dir / "metadata.json"

            with open(
                metadata_path,
                "r",
                encoding="utf-8"
            ) as f:
                metadata = json.load(f)

            for method in args.methods:

                counter += 1

                print(
                    f"\n[{counter}/{total}] "
                    f"{image}, n={n}, method={method}",
                    flush=True
                )

                result = benchmark_instance(
                    C=C,
                    metadata=metadata,
                    image=image,
                    n=n,
                    seed=args.seed,
                    method=method,
                    restarts=args.restarts,
                    dp_results=dp_results,
                )

                results.append(result)

                print(f"最佳代价：{result['best_cost']}")
                print(f"平均代价：{result['mean_cost']:.2f}")
                print(f"标准差：{result['std_cost']:.2f}")
                print(f"完全恢复：{result['exact_match']}")
                print(
                    "相邻关系准确率："
                    f"{result['adjacency_accuracy']:.2%}"
                )

                if result["optimality_gap_percent"] is not None:
                    print(
                        "相对 DP 最优性差距："
                        f"{result['optimality_gap_percent']:.2f}%"
                    )

                print(
                    "总搜索时间："
                    f"{result['total_time_seconds']:.6f} 秒"
                )

                # 每完成一组配置立即保存
                save_results(results, output_path)

    print("\n" + "=" * 70)
    print("全部实验完成！")
    print(f"实验结果：{output_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
