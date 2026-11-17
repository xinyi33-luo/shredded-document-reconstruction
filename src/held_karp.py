
from pathlib import Path
import argparse
import json
import time

import numpy as np


if __package__:
    from .matching_cost import load_strips, compute_cost_matrix
else:
    from matching_cost import load_strips, compute_cost_matrix



PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"


def held_karp(cost_matrix):
    """
    Held-Karp 动态规划：最短有向 Hamilton 路径。

    参数
    ----
    cost_matrix : ndarray, shape (n, n)
        C[i, j] 表示纸条 j 放在纸条 i 右侧的代价。

    返回
    ----
    best_order : list[int]
        从左到右的最优纸条排列。
    best_cost : float
        最小总匹配代价。
    """

    C = np.asarray(cost_matrix, dtype=np.float64)

    if C.ndim != 2 or C.shape[0] != C.shape[1]:
        raise ValueError("代价矩阵必须是方阵")

    n = C.shape[0]

    if n == 0:
        raise ValueError("代价矩阵不能为空")

    if n > 16:
        raise ValueError(
            "当前实现建议 n <= 16，以控制内存和运行时间"
        )

    # 只允许对角线为 inf，其他元素必须有限
    mask = ~np.eye(n, dtype=bool)

    if not np.all(np.isfinite(C[mask])):
        raise ValueError("非对角线代价必须是有限数值")

    num_states = 1 << n
    full_mask = num_states - 1

    # dp[mask, j]：
    # 访问集合 mask 中的所有纸条，以 j 结尾的最小代价
    dp = np.full(
        (num_states, n),
        np.inf,
        dtype=np.float64
    )

    # parent[mask, j]：最优路径中 j 的前驱
    parent = np.full(
        (num_states, n),
        -1,
        dtype=np.int16
    )

    # 单个纸条作为起点，代价为 0
    for j in range(n):
        dp[1 << j, j] = 0.0

    # 遍历所有非空子集
    for mask in range(1, num_states):

        # 枚举当前路径的最后一张纸条
        for j in range(n):

            if not (mask & (1 << j)):
                continue

            prev_mask = mask ^ (1 << j)

            if prev_mask == 0:
                continue

            # 枚举 j 的前驱 i
            for i in range(n):

                if not (prev_mask & (1 << i)):
                    continue

                candidate = dp[prev_mask, i] + C[i, j]

                if candidate < dp[mask, j]:
                    dp[mask, j] = candidate
                    parent[mask, j] = i

    # 所有纸条均已访问，终点可以是任意纸条
    end = int(np.argmin(dp[full_mask]))
    best_cost = float(dp[full_mask, end])

    # 回溯恢复排列
    best_order = []
    mask = full_mask
    current = end

    while current != -1:
        best_order.append(current)

        previous = int(parent[mask, current])
        mask ^= 1 << current
        current = previous

    best_order.reverse()

    return best_order, best_cost


def solve(cost_matrix, *, seed=42):
    """
    统一评价接口：使用 Held-Karp 动态规划求解最优排列。

    参数
    ----
    cost_matrix : ndarray
        有向 SSD 匹配代价矩阵。
    seed : int
        为兼容统一评价接口而保留。
        Held-Karp 是确定性算法，不使用随机种子。

    返回
    ----
    list[int]
        最优纸条排列。
    """
    best_order, _ = held_karp(cost_matrix)
    return best_order



def evaluate_order(order, metadata):
    """计算排列恢复的评价指标。"""

    true_order = metadata["correct_order"]
    n = len(true_order)

    if len(order) != n:
        raise ValueError("恢复排列与真实排列长度不一致")

    exact_match = order == true_order

    true_edges = set(
        zip(true_order[:-1], true_order[1:])
    )

    predicted_edges = set(
        zip(order[:-1], order[1:])
    )

    correct_edges = len(true_edges & predicted_edges)

    adjacency_accuracy = (
        correct_edges / (n - 1) if n > 1 else 1.0
    )

    return exact_match, adjacency_accuracy


def main():

    parser = argparse.ArgumentParser(
        description="Held-Karp optimal strip reconstruction"
    )

    parser.add_argument(
        "--image",
        default="kodim07"
    )

    parser.add_argument(
        "--n",
        type=int,
        default=8
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    args = parser.parse_args()

    instance_dir = (
        DATA_DIR
        / args.image
        / f"n{args.n:03d}_seed{args.seed}"
    )

    strips = load_strips(instance_dir)

    # 计时只包含 DP 搜索，不包含 SSD 矩阵计算
    C = compute_cost_matrix(strips)

    start = time.perf_counter()

    best_order, best_cost = held_karp(C)

    elapsed = time.perf_counter() - start

    # 验证输出排列是否合法
    assert sorted(best_order) == list(range(args.n))

    # 验证返回的代价与排列实际代价一致
    actual_cost = sum(
        C[best_order[i], best_order[i + 1]]
        for i in range(args.n - 1)
    )

    assert np.isclose(actual_cost, best_cost)

    print(f"图片：{args.image}")
    print(f"纸条数量：{args.n}")
    print(f"最优排列：{best_order}")
    print(f"最小匹配代价：{best_cost:.0f}")
    print(f"DP 搜索耗时：{elapsed:.4f} 秒")

    metadata_path = instance_dir / "metadata.json"

    if metadata_path.exists():
        with open(
            metadata_path, "r", encoding="utf-8"
        ) as f:
            metadata = json.load(f)

        exact, adjacency = evaluate_order(
            best_order, metadata
        )

        print(f"真实排列：{metadata['correct_order']}")
        print(f"完全恢复：{exact}")
        print(f"相邻关系准确率：{adjacency:.2%}")


if __name__ == "__main__":
    main()
