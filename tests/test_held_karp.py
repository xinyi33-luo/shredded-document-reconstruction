from pathlib import Path
import sys
import itertools
import time

import numpy as np

# 将 src/ 加入 Python 模块搜索路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from matching_cost import load_strips, compute_cost_matrix
from held_karp import held_karp


def brute_force(C):
    """枚举所有排列，寻找最小匹配代价。"""

    n = C.shape[0]
    best_cost = float("inf")
    best_order = None

    for order in itertools.permutations(range(n)):
        cost = sum(
            C[order[i], order[i + 1]]
            for i in range(n - 1)
        )

        if cost < best_cost:
            best_cost = cost
            best_order = list(order)

    return best_order, best_cost


def test_instance(image, n, seed=42):

    instance_dir = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / image
        / f"n{n:03d}_seed{seed}"
    )

    strips = load_strips(instance_dir)
    C = compute_cost_matrix(strips)

    start = time.perf_counter()
    dp_order, dp_cost = held_karp(C)
    dp_time = time.perf_counter() - start

    start = time.perf_counter()
    brute_order, brute_cost = brute_force(C)
    brute_time = time.perf_counter() - start

    print(f"\n图片：{image}，纸条数量：{n}")

    print(f"DP 最优排列：{dp_order}")
    print(f"穷举最优排列：{brute_order}")

    print(f"DP 最优代价：{dp_cost:.0f}")
    print(f"穷举最优代价：{brute_cost:.0f}")

    print(f"DP 耗时：{dp_time:.6f} 秒")
    print(f"穷举耗时：{brute_time:.6f} 秒")

    assert np.isclose(dp_cost, brute_cost), (
        "DP 与穷举法的最优代价不一致！"
    )

    print("验证通过：DP 与穷举法得到相同的最优代价。")


if __name__ == "__main__":

    test_instance("kodim07", 6)
    test_instance("kodim07", 8)
