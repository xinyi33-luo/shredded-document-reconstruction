"""只用于评价器测试的入口，不是实际拼接算法。"""

import time

import numpy as np


def identity(cost_matrix, *, seed=42):
    return np.arange(len(cost_matrix))


def invalid(cost_matrix, *, seed=42):
    return [0] * len(cost_matrix)


def broken(cost_matrix, *, seed=42):
    raise RuntimeError("test failure")


def slow(cost_matrix, *, seed=42):
    time.sleep(10)
    return list(range(len(cost_matrix)))


def mutate(cost_matrix, *, seed=42):
    cost_matrix[:] = 0
    return list(range(len(cost_matrix)))


def allocate(cost_matrix, *, seed=42):
    # 实际触碰内存，操作系统应记录这个分配，即使它在返回前已释放。
    memory = np.ones(64 * 1024 * 1024, dtype=np.uint8)
    assert memory.sum() == memory.size
    del memory
    return list(range(len(cost_matrix)))
