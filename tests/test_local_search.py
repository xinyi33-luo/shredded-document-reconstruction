
from pathlib import Path
import sys

import numpy as np

# 将 src/ 加入 Python 模块搜索路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from matching_cost import load_strips, compute_cost_matrix
from held_karp import held_karp
from local_search import (
    total_cost,
    generate_neighbors,
    local_search,
    multi_start_local_search,
)


METHODS = ["swap", "insertion"]


def load_instance(image="kodim07", n=8, seed=42):
    """读取已有的 Kodak 测试实例。"""

    instance_dir = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / image
        / f"n{n:03d}_seed{seed}"
    )

    strips = load_strips(instance_dir)
    return compute_cost_matrix(strips)


def check_valid_order(order, n):
    """检查排列是否包含 0 到 n-1，且没有重复。"""
    assert sorted(order) == list(range(n))


def test_neighbors():
    """测试两种邻域操作是否正确。"""

    print("\n[测试 1] 邻域生成")

    order = [0, 1, 2, 3]
    n = len(order)

    for method in METHODS:
        neighbors = list(generate_neighbors(order, method))

        # Swap 和 Insertion 都应产生 n(n-1)/2
        # 个不同的邻居（Insertion 的有向移动会有重复结果）
        expected = n * (n - 1) // 2 if method == "swap" else n * (n - 1)

        assert len(neighbors) == expected

        for neighbor in neighbors:
            check_valid_order(neighbor, n)
            assert neighbor != order

        # 检查邻域中没有重复排列
        unique_neighbors = {
            tuple(neighbor) for neighbor in neighbors
        }

        if method == "swap":
            assert len(unique_neighbors) == expected
        else:
            # Insertion 会出现重复结果，例如
            # 移动 0 到位置 1 与移动 1 到位置 0
            assert len(unique_neighbors) <= expected

        print(
            f"{method}: 生成 {len(neighbors)} 个候选，"
            f"其中 {len(unique_neighbors)} 个不同排列"
        )

    print("通过：邻域生成正确")


def test_local_optimality(C, method):
    """检查单次局部搜索的输出是否为局部最优。"""

    n = C.shape[0]
    initial_order = list(range(n))

    initial_cost = total_cost(initial_order, C)

    order, cost, iterations = local_search(
        C,
        initial_order,
        method=method
    )

    check_valid_order(order, n)

    # 搜索不能使目标函数变差
    assert cost <= initial_cost + 1e-8

    # 返回的代价必须与直接计算一致
    assert np.isclose(cost, total_cost(order, C))

    # 搜索终止后，不存在严格更优的邻居
    for neighbor in generate_neighbors(order, method):
        neighbor_cost = total_cost(neighbor, C)

        assert neighbor_cost >= cost - 1e-8, (
            f"{method} 未达到局部最优！"
        )

    assert iterations >= 0

    print(
        f"{method}: 初始代价={initial_cost:.0f}, "
        f"最终代价={cost:.0f}, "
        f"改进次数={iterations}"
    )


def test_reproducibility(C, method):
    """检查相同随机种子下的结果是否一致。"""

    result1 = multi_start_local_search(
        C, method=method, restarts=10, seed=42
    )

    result2 = multi_start_local_search(
        C, method=method, restarts=10, seed=42
    )

    assert result1[0] == result2[0]
    assert np.isclose(result1[1], result2[1])
    assert result1[2] == result2[2]

    print(f"{method}: 随机重启结果可复现")


def test_against_dp(C, method):
    """与 DP 全局最优代价比较。"""

    dp_order, dp_cost = held_karp(C)

    order, cost, iterations = multi_start_local_search(
        C,
        method=method,
        restarts=10,
        seed=42
    )

    check_valid_order(order, C.shape[0])

    assert cost >= dp_cost - 1e-8, (
        "局部搜索代价小于 DP 全局最优代价，"
        "可能存在算法错误"
    )

    gap = (
        (cost - dp_cost) / dp_cost * 100
        if dp_cost > 0
        else 0.0
    )

    print(
        f"{method}: 局部搜索代价={cost:.0f}, "
        f"DP 最优代价={dp_cost:.0f}, "
        f"Gap={gap:.2f}%"
    )


def test_invalid_inputs(C):
    """测试部分非法输入是否会被拒绝。"""

    n = C.shape[0]

    try:
        local_search(C, [0] * n, method="swap")
        raise AssertionError("未拒绝重复纸条的非法排列")
    except ValueError:
        pass

    try:
        local_search(C, list(range(n)), method="unknown")
        raise AssertionError("未拒绝非法邻域操作")
    except ValueError:
        pass

    try:
        multi_start_local_search(C, restarts=0)
        raise AssertionError("未拒绝 restarts=0")
    except ValueError:
        pass

    print("通过：非法输入检查")


def main():
    print("=" * 65)
    print("Local Search 正确性验证")
    print("=" * 65)

    test_neighbors()

    print("\n[测试 2] Kodak 实例及局部最优性")
    C = load_instance()

    for method in METHODS:
        test_local_optimality(C, method)

    print("\n[测试 3] 随机重启可复现性")
    for method in METHODS:
        test_reproducibility(C, method)

    print("\n[测试 4] 与 Held-Karp 全局最优解比较")
    for method in METHODS:
        test_against_dp(C, method)

    print("\n[测试 5] 非法输入")
    test_invalid_inputs(C)

    print("\n" + "=" * 65)
    print("全部测试通过！")
    print("=" * 65)


if __name__ == "__main__":
    main()
