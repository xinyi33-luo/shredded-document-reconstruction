
from pathlib import Path
import argparse
import json
import time

import numpy as np


if __package__:
    from .matching_cost import load_strips, compute_cost_matrix
    from .held_karp import evaluate_order
else:
    from matching_cost import load_strips, compute_cost_matrix
    from held_karp import evaluate_order



PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"


def total_cost(order, cost_matrix):
    """
    计算一个排列的总匹配代价。
    不包含最后一张纸条到第一张纸条的连接。
    """
    return float(sum(
        cost_matrix[order[i], order[i + 1]]
        for i in range(len(order) - 1)
    ))


def generate_neighbors(order, method):
    """
    生成当前排列的所有邻居。

    method:
        swap      - 交换两个位置
        insertion - 将一个元素移动到另一个位置
    """
    n = len(order)

    if method == "swap":
        for i in range(n):
            for j in range(i + 1, n):
                neighbor = order.copy()
                neighbor[i], neighbor[j] = (
                    neighbor[j], neighbor[i]
                )
                yield neighbor

    elif method == "insertion":
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue

                neighbor = order.copy()
                item = neighbor.pop(i)
                neighbor.insert(j, item)

                yield neighbor

    else:
        raise ValueError(
            "method 必须为 'swap' 或 'insertion'"
        )


def local_search(cost_matrix, initial_order, method="swap"):
    """
    Best Improvement 局部搜索。

    每轮遍历所有邻居，选择代价最低的改进。
    如果没有更优邻居，则停止。

    返回：
        best_order
        best_cost
        iterations
    """
    C = np.asarray(cost_matrix, dtype=np.float64)
    n = C.shape[0]

    if C.ndim != 2 or C.shape[1] != n:
        raise ValueError("代价矩阵必须为方阵")

    if method not in ("swap", "insertion"):
        raise ValueError("不支持的邻域操作")

    current_order = list(initial_order)

    if sorted(current_order) != list(range(n)):
        raise ValueError("初始排列不合法")

    current_cost = total_cost(current_order, C)
    iterations = 0

    while True:
        best_neighbor = None
        best_neighbor_cost = current_cost

        for neighbor in generate_neighbors(
            current_order, method
        ):
            neighbor_cost = total_cost(neighbor, C)

            if neighbor_cost < best_neighbor_cost:
                best_neighbor = neighbor
                best_neighbor_cost = neighbor_cost

        # 没有找到更优邻居，达到局部最优
        if best_neighbor is None:
            break

        current_order = best_neighbor
        current_cost = best_neighbor_cost
        iterations += 1

    return current_order, current_cost, iterations


def multi_start_local_search(
    cost_matrix,
    method="swap",
    restarts=10,
    seed=42
):
    """
    多次随机初始化局部搜索。

    返回：
        best_order
        best_cost
        total_iterations
    """
    if restarts < 1:
        raise ValueError("restarts 必须 >= 1")

    C = np.asarray(cost_matrix, dtype=np.float64)
    n = C.shape[0]

    rng = np.random.default_rng(seed)

    best_order = None
    best_cost = float("inf")
    total_iterations = 0

    for _ in range(restarts):

        initial_order = rng.permutation(n).tolist()

        order, cost, iterations = local_search(
            C,
            initial_order,
            method=method
        )

        total_iterations += iterations

        if cost < best_cost:
            best_order = order
            best_cost = cost

    return best_order, best_cost, total_iterations


def solve(cost_matrix, *, seed=42):
    """
    统一评价接口：多起点 Insertion 局部搜索。

    默认配置：
        method = "insertion"
        restarts = 10

    返回：
        list[int]，从左到右的最佳纸条排列。
    """
    best_order, _, _ = multi_start_local_search(
        cost_matrix,
        method="insertion",
        restarts=10,
        seed=seed
    )
    return best_order


def main():

    parser = argparse.ArgumentParser(
        description="Local search for strip reconstruction"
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

    parser.add_argument(
        "--method",
        choices=["swap", "insertion"],
        default="swap"
    )

    parser.add_argument(
        "--restarts",
        type=int,
        default=10
    )

    args = parser.parse_args()

    instance_dir = (
        DATA_DIR
        / args.image
        / f"n{args.n:03d}_seed{args.seed}"
    )

    strips = load_strips(instance_dir)
    C = compute_cost_matrix(strips)

    start = time.perf_counter()

    order, cost, iterations = multi_start_local_search(
        C,
        method=args.method,
        restarts=args.restarts,
        seed=args.seed
    )

    elapsed = time.perf_counter() - start

    print(f"图片：{args.image}")
    print(f"纸条数量：{args.n}")
    print(f"邻域操作：{args.method}")
    print(f"随机重启次数：{args.restarts}")
    print(f"恢复排列：{order}")
    print(f"总匹配代价：{cost:.0f}")
    print(f"总改进次数：{iterations}")
    print(f"局部搜索耗时：{elapsed:.6f} 秒")

    metadata_path = instance_dir / "metadata.json"

    if metadata_path.exists():
        with open(
            metadata_path,
            "r",
            encoding="utf-8"
        ) as f:
            metadata = json.load(f)

        exact, adjacency = evaluate_order(
            order, metadata
        )

        print(f"真实排列：{metadata['correct_order']}")
        print(f"完全恢复：{exact}")
        print(f"相邻关系准确率：{adjacency:.2%}")


if __name__ == "__main__":
    main()
