
from pathlib import Path
import argparse
import csv
import json
import statistics
import sys
import time

import numpy as np

# 项目路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

# 导入 src/ 中已有的模块
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from matching_cost import load_strips, compute_cost_matrix
from held_karp import held_karp, evaluate_order


# 实验配置
IMAGES = [
    "kodim01", "kodim02", "kodim05", "kodim07",
    "kodim08", "kodim13", "kodim14", "kodim16",
    "kodim20", "kodim21"
]

STRIP_COUNTS = [6, 8, 12, 16]

FIELDNAMES = [
    "image",
    "n",
    "seed",
    "optimal_cost",
    "exact_match",
    "adjacency_accuracy",
    "median_time_seconds",
    "min_time_seconds",
    "max_time_seconds",
    "repeats",
    "optimal_order"
]


def benchmark_instance(image, n, seed, repeats):
    """
    对单个实验实例进行 DP 性能测试。

    计时仅包含 Held-Karp 搜索过程，
    不包含读取图片、计算 SSD 和结果评价。
    """

    instance_dir = (
        DATA_DIR
        / image
        / f"n{n:03d}_seed{seed}"
    )

    # 读取纸条并计算 SSD 代价矩阵
    strips = load_strips(instance_dir)
    C = compute_cost_matrix(strips)

    if C.shape != (n, n):
        raise ValueError(
            f"代价矩阵维度错误：{C.shape}"
        )

    times = []
    orders = []
    costs = []

    # 重复计时
    for _ in range(repeats):

        start = time.perf_counter()

        order, cost = held_karp(C)

        elapsed = time.perf_counter() - start

        # 检查输出排列合法性
        if sorted(order) != list(range(n)):
            raise AssertionError("DP 返回了非法排列")

        # 检查目标函数计算一致性
        calculated_cost = sum(
            C[order[i], order[i + 1]]
            for i in range(n - 1)
        )

        if not np.isclose(calculated_cost, cost):
            raise AssertionError(
                "DP 返回的最优代价与排列代价不一致"
            )

        times.append(elapsed)
        orders.append(order)
        costs.append(cost)

    # 检查重复运行结果是否一致
    for order, cost in zip(orders[1:], costs[1:]):
        if order != orders[0] or not np.isclose(cost, costs[0]):
            raise AssertionError(
                "同一实例重复运行得到不同的结果"
            )

    best_order = orders[0]
    best_cost = costs[0]

    # 读取真实排列，仅用于评价
    metadata_path = instance_dir / "metadata.json"

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    exact_match, adjacency_accuracy = evaluate_order(
        best_order, metadata
    )

    return {
        "image": image,
        "n": n,
        "seed": seed,
        "optimal_cost": int(round(best_cost)),
        "exact_match": exact_match,
        "adjacency_accuracy": adjacency_accuracy,
        "median_time_seconds": statistics.median(times),
        "min_time_seconds": min(times),
        "max_time_seconds": max(times),
        "repeats": repeats,
        "optimal_order": json.dumps(best_order)
    }


def main():

    parser = argparse.ArgumentParser(
        description="Benchmark Held-Karp DP"
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help="运行全部 10 张图片"
    )

    parser.add_argument(
        "--image",
        default="kodim07",
        choices=IMAGES,
        help="单张图片测试时使用的图片"
    )

    parser.add_argument(
        "--n",
        type=int,
        nargs="+",
        default=STRIP_COUNTS,
        help="要测试的纸条数量"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="每组实例重复运行次数"
    )

    args = parser.parse_args()

    if args.repeats < 1:
        parser.error("--repeats 必须大于等于 1")

    if any(n not in [6, 8, 12, 16] for n in args.n):
        parser.error("当前只支持 n=6,8,12,16")

    images = IMAGES if args.all else [args.image]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 单张图片和批量实验分别保存，避免覆盖
    if args.all:
        output_path = RESULTS_DIR / "dp_benchmark.csv"
    else:
        output_path = (
            RESULTS_DIR / f"dp_benchmark_{args.image}.csv"
        )

    results = []

    total = len(images) * len(args.n)
    count = 0

    print("=" * 65)
    print("Held-Karp 动态规划性能实验")
    print(f"图片数量：{len(images)}")
    print(f"纸条规模：{args.n}")
    print(f"随机种子：{args.seed}")
    print(f"每组重复次数：{args.repeats}")
    print(f"总实验实例：{total}")
    print("=" * 65)

    for image in images:
        for n in args.n:

            count += 1

            print(
                f"\n[{count}/{total}] "
                f"{image}, n={n}",
                flush=True
            )

            result = benchmark_instance(
                image, n, args.seed, args.repeats
            )

            results.append(result)

            print(
                f"最优代价：{result['optimal_cost']}"
            )

            print(
                f"完全恢复：{result['exact_match']}"
            )

            print(
                "相邻关系准确率："
                f"{result['adjacency_accuracy']:.2%}"
            )

            print(
                "搜索时间中位数："
                f"{result['median_time_seconds']:.6f} 秒"
            )

            # 每完成一个实例就保存，避免中途终止丢失结果
            with open(
                output_path,
                "w",
                newline="",
                encoding="utf-8-sig"
            ) as f:

                writer = csv.DictWriter(
                    f,
                    fieldnames=FIELDNAMES
                )

                writer.writeheader()
                writer.writerows(results)

    print("\n" + "=" * 65)
    print("实验完成！")
    print(f"结果已保存：{output_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()
