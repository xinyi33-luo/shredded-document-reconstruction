from pathlib import Path
import argparse
import json

import numpy as np
from PIL import Image


# 项目根目录：脚本所在文件夹的上一级
PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = PROJECT_ROOT / "data" / "raw" / "kodak"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"


def split_and_shuffle(image, n_strips, seed=42):
    """Return shuffled equal-width strip views and their original indices."""
    width = image.shape[1]
    if n_strips < 2:
        raise ValueError("纸条数量必须至少为 2")
    if width % n_strips != 0:
        raise ValueError(
            f"图片宽度 {width} 不能被 {n_strips} 整除，"
            "无法进行无损等宽切割。"
        )
    strips = np.split(image, n_strips, axis=1)
    permutation = np.random.default_rng(seed).permutation(n_strips).tolist()
    return [strips[i] for i in permutation], permutation


def generate_strips(image_path, n_strips, seed=42):
    """
    将一张图片切成等宽竖条，随机打乱并保存。

    参数
    ----
    image_path : Path
        原始图片路径
    n_strips : int
        纸条数量
    seed : int
        随机种子
    """

    # 1. 读取图片并统一转换为 RGB
    with Image.open(image_path) as img:
        image = np.asarray(img.convert("RGB")).copy()

    height, width, channels = image.shape

    # permutation[j] 表示打乱后位置 j
    # 放的是原始编号为多少的纸条
    shuffled_strips, permutation = split_and_shuffle(image, n_strips, seed)
    strip_width = width // n_strips

    # 4. 计算正确的恢复顺序
    # correct_order[k] 表示原始第 k 条纸条
    # 在打乱后数组中的位置
    correct_order = np.argsort(permutation).tolist()

    # 5. 创建输出目录
    output_path = (
        OUTPUT_DIR
        / image_path.stem
        / f"n{n_strips:03d}_seed{seed}"
    )
    output_path.mkdir(parents=True, exist_ok=True)

    strips_dir = output_path / "strips"
    strips_dir.mkdir(exist_ok=True)

    # 6. 保存打乱后的纸条
    # strip_000.png 表示打乱后第 0 个位置，
    # 并不代表它原来是第 0 条
    for j, strip in enumerate(shuffled_strips):
        Image.fromarray(strip).save(
            strips_dir / f"strip_{j:03d}.png"
        )

    # 7. 生成打乱后的拼接预览
    shuffled_image = np.concatenate(
        shuffled_strips, axis=1
    )
    Image.fromarray(shuffled_image).save(
        output_path / "shuffled.png"
    )

    # 8. 使用正确顺序重新拼接
    restored_strips = [
        shuffled_strips[j] for j in correct_order
    ]
    restored_image = np.concatenate(
        restored_strips, axis=1
    )

    # 逐像素验证恢复结果
    if not np.array_equal(restored_image, image):
        raise RuntimeError("恢复验证失败！")

    Image.fromarray(restored_image).save(
        output_path / "ground_truth.png"
    )

    # 9. 保存实验元数据
    metadata = {
        "source_image": image_path.name,
        "image_height": height,
        "image_width": width,
        "channels": channels,
        "n_strips": n_strips,
        "strip_width": strip_width,
        "seed": seed,
        "permutation": permutation,
        "correct_order": correct_order,
        "verified": True,
    }

    with open(
        output_path / "metadata.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"原始图片：{image_path.name}")
    print(f"图片尺寸：{width} × {height}")
    print(f"纸条数量：{n_strips}")
    print(f"每条宽度：{strip_width}")
    print(f"打乱顺序：{permutation}")
    print(f"恢复顺序：{correct_order}")
    print("逐像素恢复验证：通过")
    print(f"结果保存至：{output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate shuffled vertical image strips"
    )

    parser.add_argument(
        "--image",
        type=str,
        default="kodim07.png",
        help="原始图片文件名",
    )

    parser.add_argument(
        "--n",
        type=int,
        default=8,
        help="纸条数量",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子",
    )

    args = parser.parse_args()

    image_path = INPUT_DIR / args.image

    if not image_path.is_file():
        raise FileNotFoundError(
            f"找不到图片：{image_path}"
        )

    generate_strips(
        image_path=image_path,
        n_strips=args.n,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
