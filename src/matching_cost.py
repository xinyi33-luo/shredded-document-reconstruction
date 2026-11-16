from pathlib import Path
import argparse

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"


def load_strips(instance_dir):
    """按文件名顺序读取一组打乱后的纸条。"""

    strip_dir = instance_dir / "strips"
    paths = sorted(strip_dir.glob("strip_*.png"))

    if not paths:
        raise FileNotFoundError(
            f"没有找到纸条图片：{strip_dir}"
        )

    strips = []

    for path in paths:
        with Image.open(path) as img:
            strip = np.asarray(
                img.convert("RGB"),
                dtype=np.float64
            )
        strips.append(strip)

    if len({strip.shape for strip in strips}) != 1:
        raise ValueError("纸条尺寸不一致")

    return np.stack(strips)


def compute_cost_matrix(strips):
    """
    使用边缘像素平方差（SSD）计算匹配代价矩阵。

    strips: (n, H, w, 3)
    返回: (n, n)
    """

    n = strips.shape[0]

    # 每张纸条的左右边界
    left_edges = strips[:, :, 0, :]
    right_edges = strips[:, :, -1, :]

    cost_matrix = np.empty((n, n), dtype=np.float64)

    for i in range(n):
        for j in range(n):
            if i == j:
                cost_matrix[i, j] = np.inf
            else:
                diff = right_edges[i] - left_edges[j]
                cost_matrix[i, j] = np.sum(diff ** 2)

    return cost_matrix


def main():
    parser = argparse.ArgumentParser(
        description="Compute SSD matching cost matrix"
    )

    parser.add_argument(
        "--image",
        default="kodim07",
        help="图片编号对应的目录名"
    )

    parser.add_argument(
        "--n",
        type=int,
        default=8,
        help="纸条数量"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子"
    )

    args = parser.parse_args()

    instance_dir = (
        DATA_DIR
        / args.image
        / f"n{args.n:03d}_seed{args.seed}"
    )

    strips = load_strips(instance_dir)
    cost_matrix = compute_cost_matrix(strips)

    print("匹配代价矩阵：")
    print(cost_matrix)

    # 保存矩阵，供后续算法直接使用
    np.save(instance_dir / "cost_matrix.npy", cost_matrix)

    print(
        "\n已保存至：",
        instance_dir / "cost_matrix.npy"
    )


if __name__ == "__main__":
    main()
