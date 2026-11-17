"""全局束搜索：每层保留累计拼接代价最低的若干条部分路径。

单组：python src/beam_search.py --image kodim07 --n 8 --beam-width 100
批量：python src/beam_search.py --all --beam-width 100
统一入口：solve(cost_matrix, *, seed=42, beam_width=100) -> list[int]
"""

import argparse
from heapq import nsmallest
import json
from numbers import Integral
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_BEAM_WIDTH = 100


def solve(cost_matrix, *, seed=42, beam_width=DEFAULT_BEAM_WIDTH):
    """返回从左到右、不闭环的纸条排列，不读答案、不修改输入。

    初始考虑全部 n 个单纸条起点；扩展到两张后开始全局保留前 B 条路径。
    每一层只比较相同长度路径的累计 SSD，不使用真实顺序或额外启发项。
    代价相同时按完整编号元组的字典序选择。算法确定性运行，忽略 seed。

    不合并具有相同已访问集合和终点的路径。用生成器扩展、大小为 B 的
    堆选择候选，避免存储整层所有路径。有限束宽不保证全局最优，也不
    保证增加束宽后的结果一定更优。详见 docs/beam_search.md。
    """
    if isinstance(beam_width, bool) or not isinstance(beam_width, Integral) or beam_width < 1:
        raise ValueError("beam_width 必须是正整数")
    beam_width = int(beam_width)
    matrix = np.asarray(cost_matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("代价矩阵必须是方阵")
    n = len(matrix)
    if n < 2:
        raise ValueError("至少需要两张纸条")
    edges = matrix[~np.eye(n, dtype=bool)]
    if not np.isfinite(edges).all() or (edges < 0).any():
        raise ValueError("非对角线代价必须为有限非负数")
    if np.isnan(matrix).any() or (matrix < 0).any():
        raise ValueError("矩阵不能包含 NaN 或负数")

    # 状态为 (累计代价, 编号路径, 已访问位掩码)。尚未用任何边时不剪枝，
    # 避免零成本同价导致起点被编号任意排除。
    beam = [(0.0, (start,), 1 << start) for start in range(n)]

    def extend(states):
        for cost, path, visited in states:
            last = path[-1]
            for next_strip in range(n):
                if visited & (1 << next_strip):
                    continue
                new_cost = cost + float(matrix[last, next_strip])
                if not np.isfinite(new_cost):
                    raise ValueError("累计拼接代价溢出，请检查矩阵尺度")
                yield new_cost, path + (next_strip,), visited | (1 << next_strip)

    for _ in range(n - 1):
        beam = nsmallest(beam_width, extend(beam), key=lambda state: (state[0], state[1]))
    return list(beam[0][1])


def run_instance(instance_dir, *, beam_width=DEFAULT_BEAM_WIDTH, solver_seed=42, timeout_s=60):
    """复用 SSD 与独立进程评价，保存按束宽区分的报告和重建图片。"""
    from PIL import Image

    if __package__:
        from .evaluation import benchmark_solver
        from .matching_cost import compute_cost_matrix, load_strips
    else:
        from evaluation import benchmark_solver
        from matching_cost import compute_cost_matrix, load_strips

    if isinstance(beam_width, bool) or not isinstance(beam_width, Integral) or beam_width < 1:
        raise ValueError("beam_width 必须是正整数")
    beam_width = int(beam_width)
    instance_dir = Path(instance_dir)
    with (instance_dir / "metadata.json").open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    strips = load_strips(instance_dir)
    if len(strips) != metadata["n_strips"]:
        raise ValueError(f"纸条数量与 metadata 不一致：{instance_dir}")
    matrix = compute_cost_matrix(strips)
    result = benchmark_solver(
        "src.beam_search:solve", matrix, metadata["correct_order"],
        seed=solver_seed, timeout_s=timeout_s, solver_kwargs={"beam_width": beam_width},
    )
    result.update(
        instance=str(instance_dir.resolve()), source_image=metadata["source_image"],
        data_seed=metadata["seed"], cost_metric="ssd_boundary_rgb",
        algorithm_variant="global_beam_cumulative_cost", reconstructed_image=None,
    )
    if result["status"] == "ok":
        pixels = np.concatenate([strips[i] for i in result["order"]], axis=1)
        image_path = instance_dir / "reconstructions" / f"beam_w{beam_width}_seed{solver_seed}.png"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pixels.astype(np.uint8)).save(image_path)
        result["reconstructed_image"] = str(image_path.resolve())

    report_path = (
        instance_dir / "evaluations" / f"src_beam_search_solve_w{beam_width}_seed{solver_seed}.json"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="kodim07", help="图片目录名，不含 .png")
    parser.add_argument("--n", type=int, default=8, help="纸条数量")
    parser.add_argument("--seed", type=int, default=42, help="数据打乱种子")
    parser.add_argument("--solver-seed", type=int, default=42, help="保留统一接口，算法不使用随机数")
    parser.add_argument("--beam-width", type=int, default=DEFAULT_BEAM_WIDTH, help="每层保留的路径数")
    parser.add_argument("--timeout", type=float, default=60, help="每组运行限额，秒")
    parser.add_argument("--all", action="store_true", help="处理该数据种子的全部已有实例")
    args = parser.parse_args()
    if args.seed < 0 or args.solver_seed < 0 or args.beam_width < 1:
        parser.error("种子必须非负，束宽必须为正整数")
    if args.n < 2 or not np.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("纸条数量至少为 2，运行限额为有限正数")
    if args.all:
        instances = sorted(
            path.parent for path in DATA_DIR.glob(f"*/n*_seed{args.seed}/metadata.json")
        )
        if not instances:
            parser.error(f"没有找到 seed={args.seed} 的数据，请先生成纸条")
    else:
        instances = [DATA_DIR / args.image / f"n{args.n:03d}_seed{args.seed}"]

    results = []
    for index, instance in enumerate(instances, start=1):
        with (instance / "metadata.json").open(encoding="utf-8") as stream:
            metadata = json.load(stream)
        expected_name = f"n{metadata['n_strips']:03d}_seed{metadata['seed']}"
        if instance.name != expected_name or metadata["seed"] != args.seed:
            raise ValueError(f"目录名与 metadata 参数不一致：{instance}")
        result = run_instance(
            instance, beam_width=args.beam_width,
            solver_seed=args.solver_seed, timeout_s=args.timeout,
        )
        results.append(result)
        print(f"[{index}/{len(instances)}] {instance.parent.name}/{instance.name}", flush=True)
        if result["status"] == "ok":
            memory = result["peak_rss_mib"]
            memory_text = f"{memory:.2f} MiB" if memory is not None else "不可用"
            print(
                f"  order={result['order']}\n"
                f"  adjacency={result['adjacency_accuracy']:.2%}, "
                f"exact={result['exact_reconstruction']}, cost={result['total_cost']:.0f}\n"
                f"  time={result['solve_time_s']:.6f} s, peak_memory={memory_text}",
                flush=True,
            )
        else:
            print(f"  {result['status']}: {result['error']}", flush=True)

    if args.all:
        if __package__:
            from .evaluation import summarize_results
        else:
            from evaluation import summarize_results
        summary = {
            "algorithm": "src.beam_search:solve",
            "algorithm_variant": "global_beam_cumulative_cost",
            "solver_kwargs": {"beam_width": args.beam_width},
            "data_seed": args.seed, "solver_seed": args.solver_seed,
            "instances": [r["instance"] for r in results],
            "by_n_strips": [
                summarize_results([r for r in results if r["n_strips"] == n])
                for n in sorted({r["n_strips"] for r in results})
            ],
        }
        summary_path = (
            DATA_DIR / f"beam_summary_w{args.beam_width}_data{args.seed}_solver{args.solver_seed}.json"
        )
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(f"汇总已保存至：{summary_path}")
    return 0 if all(r["status"] == "ok" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
