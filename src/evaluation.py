"""统一评价纸条排列：质量、SSD 代价、求解时间和进程峰值内存。

算法接口：solve(cost_matrix, *, seed=42) -> 一维整数排列。
矩阵 C[i, j] 表示 i 在左、j 在右；路径不首尾相连。
用法及指标定义见 docs/evaluation.md。无需安装额外依赖。
"""

import argparse
import ctypes
import hashlib
import importlib
import json
import multiprocessing as mp
import platform
import sys
from numbers import Integral
from pathlib import Path
from time import perf_counter

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _validate_matrix(cost_matrix):
    """接受 matching_cost.py 的非负 SSD 矩阵（对角线可为正无穷）。"""
    matrix = np.asarray(cost_matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("代价矩阵必须是方阵")
    n = len(matrix)
    if n < 2:
        raise ValueError("至少需要两张纸条，与 generate_strips.py 保持一致")
    edges = matrix[~np.eye(n, dtype=bool)]
    if not np.isfinite(edges).all() or (edges < 0).any():
        raise ValueError("非对角线代价必须为有限非负数")
    if np.isnan(matrix).any() or (matrix < 0).any():
        raise ValueError("矩阵不能包含 NaN 或负数")
    return matrix


def _validate_order(order, n):
    """拒绝重复、缺失、越界、浮点、布尔及多维编号，不隐式取整。"""
    if isinstance(order, np.ndarray):
        if order.ndim != 1:
            raise ValueError("排列必须是一维")
        order = order.tolist()
    if not isinstance(order, (list, tuple)) or len(order) != n:
        raise ValueError(f"排列必须是含 {n} 个整数的列表、元组或一维数组")
    if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, Integral) for i in order):
        raise ValueError("纸条编号必须是整数，不能是浮点数或布尔值")
    order = [int(i) for i in order]
    if set(order) != set(range(n)):
        raise ValueError(f"排列必须恰好包含 0 到 {n - 1}，不能重复或缺失")
    return order


def evaluate_order(cost_matrix, order, correct_order):
    """只计算质量指标，不运行算法；非法预测返回 invalid_order。

    输入矩阵或真实答案错误属于实验配置错误，会抛出 ValueError。
    adjacency_accuracy 为有向相邻对交集大小 / (n-1)，不是位置正确率。
    """
    matrix = _validate_matrix(cost_matrix)
    n = len(matrix)
    truth = _validate_order(correct_order, n)
    result = {
        "status": "invalid_order",
        "error": None,
        "n_strips": n,
        "order": None,
        "adjacency_accuracy": None,
        "exact_reconstruction": False,
        "total_cost": None,
    }
    try:
        predicted = _validate_order(order, n)
    except ValueError as exc:
        result["error"] = str(exc)
        return result
    true_pairs = set(zip(truth[:-1], truth[1:]))
    predicted_pairs = set(zip(predicted[:-1], predicted[1:]))
    total_cost = float(np.sum(matrix[predicted[:-1], predicted[1:]]))
    if not np.isfinite(total_cost):
        raise ValueError("总拼接代价溢出，请检查矩阵尺度")
    result.update(
        status="ok",
        order=predicted,
        adjacency_accuracy=len(true_pairs & predicted_pairs) / (n - 1),
        exact_reconstruction=predicted == truth,
        total_cost=total_cost,
    )
    return result


def _peak_rss_mib():
    """操作系统记录的当前进程生命周期峰值；1 MiB = 1024**2 字节。"""
    if sys.platform == "win32":
        from ctypes import wintypes

        class MemoryCounters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t)
                for name in (
                    "PeakWorkingSetSize", "WorkingSetSize",
                    "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                    "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                    "PagefileUsage", "PeakPagefileUsage",
                )
            ]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = MemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(
            kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        peak_bytes = counters.PeakWorkingSetSize
    elif sys.platform.startswith("linux") or sys.platform == "darwin":
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_bytes = peak if sys.platform == "darwin" else peak * 1024
    else:
        raise RuntimeError("内存计量目前仅支持 Windows、Linux 和 macOS")
    return peak_bytes / (1024 ** 2)


def _solver_worker(connection, solver_path, matrix, seed, solver_kwargs):
    """只接收代价矩阵，不接收 metadata 或真实答案。"""
    started = None
    elapsed = None
    try:
        # 同时支持 python -m src.evaluation 和 python src/evaluation.py。
        sys.path.insert(0, str(PROJECT_ROOT))
        module_name, function_name = solver_path.split(":")
        solve = getattr(importlib.import_module(module_name), function_name)
        if not callable(solve):
            raise TypeError("指定的算法入口不可调用")
        # 子进程得到独立副本，允许算法原地修改；评分仍使用主进程原矩阵。
        started = perf_counter()
        order = solve(matrix, seed=seed, **solver_kwargs)
        elapsed = perf_counter() - started
        payload = {"status": "ok", "order": order, "error": None}
    except BaseException as exc:
        if started is not None:
            elapsed = perf_counter() - started
        payload = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    try:
        payload["peak_rss_mib"] = _peak_rss_mib()
        payload["memory_error"] = None
    except Exception as exc:
        payload["peak_rss_mib"] = None
        payload["memory_error"] = f"{type(exc).__name__}: {exc}"
    payload["solve_time_s"] = elapsed
    try:
        connection.send(payload)
    finally:
        connection.close()


def benchmark_solver(
    solver_path, cost_matrix, correct_order, *, seed=42, timeout_s=60, solver_kwargs=None
):
    """在全新 spawn 进程中运行一次算法并评价，返回可序列化字典。

    solver_path 如 'src.greedy:solve'。超时覆盖启动、导入、求解和结果传输，
    solve_time_s 只覆盖 solve 调用。必须从带 __main__ 保护的脚本调用。
    算法只能在本进程内计算，不得另开子进程或读取真实答案。
    solver_kwargs 是可选的 JSON 参数字典，例如 {"beam_width": 100}。
    """
    matrix = _validate_matrix(cost_matrix)
    truth = _validate_order(correct_order, len(matrix))
    if not isinstance(solver_path, str) or solver_path.count(":") != 1:
        raise ValueError("算法入口格式必须是 模块:函数，例如 src.greedy:solve")
    if not np.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("timeout_s 必须是有限正数")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed 必须是非负整数")
    seed = int(seed)
    if solver_kwargs is None:
        solver_kwargs = {}
    if not isinstance(solver_kwargs, dict) or any(
        not isinstance(key, str) for key in solver_kwargs
    ):
        raise ValueError("solver_kwargs 必须是键为字符串的字典")
    if {"seed", "cost_matrix"} & solver_kwargs.keys():
        raise ValueError("solver_kwargs 不能覆盖 seed 或 cost_matrix")
    # 固定为 JSON 可表达的参数，复制后传入进程并记录，避免静默遗漏配置。
    solver_kwargs = json.loads(json.dumps(solver_kwargs, allow_nan=False))
    result = {
        "schema_version": 1,
        "algorithm": solver_path,
        "solver_seed": seed,
        "solver_kwargs": solver_kwargs,
        "timeout_s": float(timeout_s),
        "status": "error",
        "error": None,
        "n_strips": len(matrix),
        "order": None,
        "adjacency_accuracy": None,
        "exact_reconstruction": False,
        "total_cost": None,
        "solve_time_s": None,
        "peak_rss_mib": None,
        "memory_error": None,
        "memory_scope": "worker_process_lifetime_peak_before_result_transfer",
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
    }
    context = mp.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(
        target=_solver_worker,
        args=(send, solver_path, matrix, seed, solver_kwargs),
        daemon=True,
    )
    wall_start = perf_counter()
    try:
        process.start()
        send.close()
        remaining = max(0, timeout_s - (perf_counter() - wall_start))
        if receive.poll(remaining):
            payload = receive.recv()
            for key in ("solve_time_s", "peak_rss_mib", "memory_error"):
                result[key] = payload[key]
            if payload["status"] == "ok":
                result.update(evaluate_order(matrix, payload["order"], truth))
            else:
                result.update(status="error", error=payload["error"])
        else:
            result.update(status="timeout", error=f"超过 {timeout_s} 秒运行限额")
    except EOFError:
        result.update(status="error", error="算法进程退出，未返回结果")
    finally:
        if process.pid is not None:
            process.join(timeout=0.2)
            if process.is_alive():
                process.terminate()
                process.join()
            process.close()
        receive.close()
        send.close()
    return result


def summarize_results(results):
    """汇总同一算法、参数和规模的一组运行；失败计入完全恢复率分母。"""
    results = list(results)
    if not results:
        raise ValueError("没有可汇总的结果")
    configurations = {
        (r["algorithm"], r["n_strips"], json.dumps(r.get("solver_kwargs", {}), sort_keys=True))
        for r in results
    }
    if len(configurations) != 1:
        raise ValueError("请按算法、算法参数和纸条数量分组后汇总")
    valid = [r for r in results if r["status"] == "ok"]
    summary = {
        "algorithm": results[0]["algorithm"],
        "solver_kwargs": results[0].get("solver_kwargs", {}),
        "n_strips": results[0]["n_strips"],
        "n_runs": len(results),
        "n_valid": len(valid),
        "n_failed": len(results) - len(valid),
        "exact_reconstruction_rate": sum(
            r["status"] == "ok" and r["exact_reconstruction"] for r in results
        ) / len(results),
    }
    for metric in ("adjacency_accuracy", "total_cost", "solve_time_s", "peak_rss_mib"):
        values = [r[metric] for r in valid if r[metric] is not None]
        summary[metric] = {
            "count": len(values),
            "mean": float(np.mean(values)) if values else None,
            "std": float(np.std(values, ddof=0)) if values else None,
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", required=True, help="例如 src.greedy:solve")
    parser.add_argument("--image", default="kodim07", help="目录名，不含 .png")
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42, help="数据打乱种子")
    parser.add_argument("--solver-seed", type=int, default=42, help="算法随机种子")
    parser.add_argument("--timeout", type=float, default=60, help="单次运行限额，秒")
    parser.add_argument("--solver-kwargs", type=json.loads, help="算法关键字参数的 JSON 对象")
    parser.add_argument("--output", type=Path, help="可选的 JSON 输出路径")
    args = parser.parse_args()

    instance = PROJECT_ROOT / "data" / "processed" / args.image / f"n{args.n:03d}_seed{args.seed}"
    with (instance / "metadata.json").open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    if metadata["n_strips"] != args.n or metadata["seed"] != args.seed:
        raise ValueError("metadata 与命令行的纸条数量或数据种子不一致")

    # 在主进程中调用同一 SSD 实现，避免使用数据变化后残留的过期矩阵。
    if __package__:
        from .matching_cost import compute_cost_matrix, load_strips
    else:
        from matching_cost import compute_cost_matrix, load_strips
    strips = load_strips(instance)
    if len(strips) != args.n:
        raise ValueError("实际纸条数量与 metadata 不一致")
    matrix = compute_cost_matrix(strips)
    result = benchmark_solver(
        args.algorithm, matrix, metadata["correct_order"],
        seed=args.solver_seed, timeout_s=args.timeout,
        solver_kwargs=args.solver_kwargs,
    )
    result.update(instance=str(instance), source_image=metadata["source_image"],
                  data_seed=args.seed, cost_metric="ssd_boundary_rgb")
    name = args.algorithm.replace(":", "_").replace(".", "_")
    if result["solver_kwargs"]:
        parameters = json.dumps(result["solver_kwargs"], sort_keys=True).encode("utf-8")
        name += "_params" + hashlib.sha256(parameters).hexdigest()[:12]
    output = args.output or instance / "evaluations" / f"{name}_seed{args.solver_seed}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    output.write_text(content + "\n", encoding="utf-8")
    print(content)
    print(f"评价结果已保存至：{output}")
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
