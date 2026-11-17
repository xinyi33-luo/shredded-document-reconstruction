"""多起点、向右扩展的最近邻贪心算法。

solve 只根据代价矩阵返回排列；命令行入口负责读取数据、统一评价和保存图片。
单组：python -m src.greedy --image kodim07 --n 8
批量：python -m src.greedy --all
"""

import argparse
import json
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"


def solve(cost_matrix, *, seed=42):
    """输入有向代价矩阵，返回总成本最低的多起点贪心排列。

    分别从每张纸条出发，每步将当前纸条右侧代价最小的未使用纸条接上。
    候选边同价时选编号较小者；完整路径同价时保留起点编号较小者。
    本算法确定性运行，接受 seed 以兼容评价接口，但不使用随机数。

    C[i, j] 表示 i 在左、j 在右，不计算末尾回到起点的边。
    不修改输入，不读取真实顺序，不保证全局最优。
    时间复杂度 O(n^3)；搜索额外空间 O(n)，矩阵及输入检查占 O(n^2)。
    """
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

    best_order = None
    best_cost = np.inf
    for start in range(n):
        used = np.zeros(n, dtype=bool)
        used[start] = True
        order = [start]
        total_cost = 0.0

        for _ in range(n - 1):
            current = order[-1]
            # 用访问标记排除所有已用纸条，也兼容对角线不是 inf 的输入。
            candidates = np.where(used, np.inf, matrix[current])
            next_strip = int(np.argmin(candidates))
            total_cost += float(matrix[current, next_strip])
            order.append(next_strip)
            used[next_strip] = True

        if not np.isfinite(total_cost):
            raise ValueError("总拼接代价溢出，请检查矩阵尺度")
        if best_order is None or total_cost < best_cost:
            best_cost = total_cost
            best_order = order

    return best_order


def run_instance(instance_dir, *, solver_seed=42, timeout_s=60):
    """处理一组已生成的数据，返回统一报告并保存 JSON 和重建图片。

    正确顺序只传给评价器评分，不传入 solve；纯求解时间和峰值内存由
    evaluation.benchmark_solver 在独立进程中测量。
    """
    # 延迟导入：导入算法模块本身不加载图像处理或评价逻辑。
    from PIL import Image

    if __package__:
        from .evaluation import benchmark_solver
        from .matching_cost import compute_cost_matrix, load_strips
    else:
        from evaluation import benchmark_solver
        from matching_cost import compute_cost_matrix, load_strips

    instance_dir = Path(instance_dir)
    with (instance_dir / "metadata.json").open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    strips = load_strips(instance_dir)
    if len(strips) != metadata["n_strips"]:
        raise ValueError(f"纸条数量与 metadata 不一致：{instance_dir}")
    matrix = compute_cost_matrix(strips)
    result = benchmark_solver(
        "src.greedy:solve", matrix, metadata["correct_order"],
        seed=solver_seed, timeout_s=timeout_s,
    )
    result.update(
        instance=str(instance_dir.resolve()),
        source_image=metadata["source_image"],
        data_seed=metadata["seed"],
        cost_metric="ssd_boundary_rgb",
        algorithm_variant="multi_start_right_nearest_neighbor",
        reconstructed_image=None,
    )
    if result["status"] == "ok":
        reconstructed = np.concatenate([strips[i] for i in result["order"]], axis=1)
        image_path = instance_dir / "reconstructions" / f"greedy_seed{solver_seed}.png"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        # load_strips 返回 float64，但其内容来自原始 RGB uint8 像素。
        Image.fromarray(reconstructed.astype(np.uint8)).save(image_path)
        result["reconstructed_image"] = str(image_path.resolve())

    report_path = instance_dir / "evaluations" / f"src_greedy_solve_seed{solver_seed}.json"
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
    parser.add_argument("--solver-seed", type=int, default=42, help="确定性算法，保留接口参数")
    parser.add_argument("--timeout", type=float, default=60, help="每组运行限额，秒")
    parser.add_argument("--all", action="store_true", help="处理指定数据种子的全部已生成实例")
    args = parser.parse_args()
    if args.seed < 0 or args.solver_seed < 0:
        parser.error("随机种子必须非负")
    if not np.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("运行限额必须为有限正数")

    if args.all:
        instances = sorted(
            path.parent for path in DATA_DIR.glob(f"*/n*_seed{args.seed}/metadata.json")
        )
        if not instances:
            parser.error(f"未找到 seed={args.seed} 的已生成数据，请先运行数据生成脚本")
    else:
        instances = [DATA_DIR / args.image / f"n{args.n:03d}_seed{args.seed}"]

    results = []
    for index, instance in enumerate(instances, start=1):
        # 文件缺失或配置错误直接报错，不能误记为算法本身失败。
        with (instance / "metadata.json").open(encoding="utf-8") as stream:
            metadata = json.load(stream)
        expected_name = f"n{metadata['n_strips']:03d}_seed{metadata['seed']}"
        if instance.name != expected_name or metadata["seed"] != args.seed:
            raise ValueError(f"目录名与 metadata 参数不一致：{instance}")
        result = run_instance(instance, solver_seed=args.solver_seed, timeout_s=args.timeout)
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
            "algorithm": "src.greedy:solve",
            "algorithm_variant": "multi_start_right_nearest_neighbor",
            "data_seed": args.seed,
            "solver_seed": args.solver_seed,
            "instances": [r["instance"] for r in results],
            "by_n_strips": [
                summarize_results([r for r in results if r["n_strips"] == n])
                for n in sorted({r["n_strips"] for r in results})
            ],
        }
        summary_path = DATA_DIR / f"greedy_summary_data{args.seed}_solver{args.solver_seed}.json"
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(f"汇总已保存至：{summary_path}")
    return 0 if all(r["status"] == "ok" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
