"""验证方向、起点选择、合法排列及图像/评价流程。"""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from src.evaluation import evaluate_order
from src.greedy import run_instance, solve


class GreedyTests(unittest.TestCase):
    def test_multiple_starts_and_directed_open_path(self):
        matrix = np.array([[np.inf, 1, 9], [9, np.inf, 1], [1, 9, np.inf]])
        # 若闭环，三个起点等价；开放路径中这一修改使起点 1 的总成本最低。
        matrix[2, 0] = 0
        self.assertEqual(solve(matrix), [1, 2, 0])
        self.assertEqual(evaluate_order(matrix, solve(matrix), [1, 2, 0])["total_cost"], 1)

    def test_nontrivial_chain_and_input_unchanged(self):
        matrix = np.full((5, 5), 100., dtype=float)
        np.fill_diagonal(matrix, np.inf)
        truth = [3, 1, 4, 0, 2]
        for left, right in zip(truth[:-1], truth[1:]):
            matrix[left, right] = 1
        original = matrix.copy()
        self.assertEqual(solve(matrix), truth)
        np.testing.assert_array_equal(matrix, original)

    def test_ties_seed_and_zero_diagonal(self):
        matrix = np.zeros((5, 5))
        self.assertEqual(solve(matrix, seed=42), list(range(5)))
        self.assertEqual(solve(matrix, seed=99), list(range(5)))

    def test_two_strips(self):
        self.assertEqual(solve([[np.inf, 7], [2, np.inf]]), [1, 0])

    def test_random_matrices_always_return_permutation(self):
        rng = np.random.default_rng(11)
        for n in (2, 6, 8, 16, 32):
            matrix = rng.random((n, n))
            np.fill_diagonal(matrix, np.inf)
            self.assertEqual(sorted(solve(matrix)), list(range(n)))

    def test_invalid_matrix(self):
        for matrix in ([], [[0]], np.zeros((2, 3)),
                       [[np.inf, np.nan], [1, np.inf]],
                       [[np.inf, np.inf], [1, np.inf]],
                       [[np.inf, -1], [1, np.inf]]):
            with self.subTest(matrix=matrix), self.assertRaises(ValueError):
                solve(matrix)

    def test_reconstruction_and_evaluation_pipeline(self):
        # 原始 A=[0,10], B=[10,20], C=[20,30]，以 C,A,B 顺序保存。
        strips = np.array([
            [[[20] * 3, [30] * 3]],
            [[[0] * 3, [10] * 3]],
            [[[10] * 3, [20] * 3]],
        ], dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            instance = Path(directory) / "n003_seed42"
            (instance / "strips").mkdir(parents=True)
            for i, strip in enumerate(strips):
                Image.fromarray(strip).save(instance / "strips" / f"strip_{i:03d}.png")
            metadata = dict(n_strips=3, seed=42, source_image="synthetic.png",
                            correct_order=[1, 2, 0])
            (instance / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
            result = run_instance(instance)
            self.assertEqual(result["status"], "ok", result)
            self.assertTrue(result["exact_reconstruction"])
            self.assertEqual(result["total_cost"], 0)
            self.assertGreater(result["peak_rss_mib"], 0)
            expected = np.concatenate([strips[i] for i in [1, 2, 0]], axis=1)
            with Image.open(result["reconstructed_image"]) as restored:
                np.testing.assert_array_equal(np.asarray(restored), expected)
            report_path = instance / "evaluations" / "src_greedy_solve_seed42.json"
            self.assertEqual(json.loads(report_path.read_text(encoding="utf-8")), result)


if __name__ == "__main__":
    unittest.main()
