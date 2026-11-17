"""检查束宽剪枝、全起点、有向路径以及统一评价和重建接口。"""

import itertools
import json
from math import factorial
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from src.beam_search import run_instance, solve
from src.evaluation import benchmark_solver, summarize_results


def path_cost(matrix, order):
    return sum(matrix[i, j] for i, j in zip(order[:-1], order[1:]))


class BeamSearchTests(unittest.TestCase):
    def setUp(self):
        # 最便宜的首边 0->1 导致末边很贵，保留第二个候选可以避免。
        self.matrix = np.array([[np.inf, 0, 2], [1, np.inf, 100], [100, 100, np.inf]])

    def test_beam_width_changes_search(self):
        self.assertEqual(solve(self.matrix, beam_width=1), [0, 1, 2])
        self.assertEqual(solve(self.matrix, beam_width=2), [1, 0, 2])
        self.assertEqual(path_cost(self.matrix, solve(self.matrix, beam_width=2)), 3)

    def test_all_starts_even_with_width_one_and_no_closing_edge(self):
        self.assertEqual(solve([[np.inf, 7], [2, np.inf]], beam_width=1), [1, 0])

    def test_unpruned_search_matches_brute_force(self):
        rng = np.random.default_rng(42)
        for n in (3, 5, 6):
            matrix = rng.integers(0, 50, size=(n, n)).astype(float)
            np.fill_diagonal(matrix, np.inf)
            # n! 足以保留每层的所有排列，对照精确穷举而非另写一份束搜索。
            order = solve(matrix, beam_width=factorial(n))
            optimum = min(path_cost(matrix, p) for p in itertools.permutations(range(n)))
            self.assertEqual(path_cost(matrix, order), optimum)

    def test_ties_and_seed_determinism(self):
        matrix = np.zeros((5, 5))
        for width in (1, 3, 100):
            self.assertEqual(solve(matrix, seed=1, beam_width=width), list(range(5)))
            self.assertEqual(solve(matrix, seed=99, beam_width=width), list(range(5)))

    def test_input_unchanged_and_valid_permutation(self):
        rng = np.random.default_rng(17)
        for n in (6, 8, 16, 32):
            matrix = rng.random((n, n))
            np.fill_diagonal(matrix, np.inf)
            original = matrix.copy()
            self.assertEqual(sorted(solve(matrix)), list(range(n)))
            np.testing.assert_array_equal(matrix, original)

    def test_invalid_input(self):
        for width in (0, -1, True, 2.5, "10"):
            with self.subTest(width=width), self.assertRaises(ValueError):
                solve(self.matrix, beam_width=width)
        for matrix in ([], [[0]], np.zeros((2, 3)),
                       [[np.inf, np.nan], [1, np.inf]],
                       [[np.inf, -1], [1, np.inf]],
                       [[np.inf, np.inf], [1, np.inf]]):
            with self.subTest(matrix=matrix), self.assertRaises(ValueError):
                solve(matrix)

    def test_parameters_reach_worker_and_are_not_mixed_in_summary(self):
        results = [
            benchmark_solver("src.beam_search:solve", self.matrix, [1, 0, 2],
                             solver_kwargs={"beam_width": width})
            for width in (1, 2)
        ]
        self.assertEqual(results[0]["order"], [0, 1, 2])
        self.assertEqual(results[1]["order"], [1, 0, 2])
        self.assertEqual(results[1]["solver_kwargs"], {"beam_width": 2})
        self.assertEqual(summarize_results([results[1]])["solver_kwargs"], {"beam_width": 2})
        with self.assertRaises(ValueError):
            summarize_results(results)

    def test_invalid_parameter_configuration(self):
        for kwargs in ([1], {"seed": 99}, {"cost_matrix": []}, {1: "x"}, {"width": np.nan}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                benchmark_solver("src.beam_search:solve", self.matrix, [1, 0, 2],
                                 solver_kwargs=kwargs)

    def test_default_evaluation_interface(self):
        result = benchmark_solver("src.beam_search:solve", self.matrix, [1, 0, 2])
        self.assertEqual(result["status"], "ok", result)
        self.assertTrue(result["exact_reconstruction"])
        self.assertEqual(result["total_cost"], 3)

    def test_reconstruction_and_width_specific_outputs(self):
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
            for width in (2, 5):
                result = run_instance(instance, beam_width=width)
                self.assertTrue(result["exact_reconstruction"], result)
                self.assertEqual(result["total_cost"], 0)
                self.assertGreater(result["peak_rss_mib"], 0)
                self.assertEqual(result["solver_kwargs"], {"beam_width": width})
                expected = np.concatenate([strips[i] for i in [1, 2, 0]], axis=1)
                with Image.open(result["reconstructed_image"]) as restored:
                    np.testing.assert_array_equal(np.asarray(restored), expected)
                report = instance / "evaluations" / f"src_beam_search_solve_w{width}_seed42.json"
                self.assertEqual(json.loads(report.read_text(encoding="utf-8")), result)
            self.assertEqual(len(list((instance / "evaluations").glob("*.json"))), 2)


if __name__ == "__main__":
    unittest.main()
