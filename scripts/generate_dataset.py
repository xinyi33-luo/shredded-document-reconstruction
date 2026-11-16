from pathlib import Path
import sys

# 允许导入同一文件夹中的 generate_strips.py
sys.path.insert(0, str(Path(__file__).resolve().parent))

from generate_strips import generate_strips, INPUT_DIR


IMAGE_IDS = [1, 2, 5, 7, 8, 13, 14, 16, 20, 21]

STRIP_COUNTS = [6, 8, 12, 16, 24, 32]

SEED = 42


def main():
    total = len(IMAGE_IDS) * len(STRIP_COUNTS)
    completed = 0

    for image_id in IMAGE_IDS:
        image_path = INPUT_DIR / f"kodim{image_id:02d}.png"

        if not image_path.is_file():
            raise FileNotFoundError(
                f"找不到图片：{image_path}"
            )

        for n in STRIP_COUNTS:
            print(
                f"\n[{completed + 1}/{total}] "
                f"{image_path.name}, n={n}"
            )

            generate_strips(
                image_path=image_path,
                n_strips=n,
                seed=SEED,
            )

            completed += 1

    print(f"\n全部完成！成功生成 {completed} 组数据。")


if __name__ == "__main__":
    main()
