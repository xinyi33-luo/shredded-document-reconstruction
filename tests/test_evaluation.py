"""评价指标与真实子进程行为测试，不依赖实际求解算法。"""

import json
import unittest

import numpy as np

from src.evaluation import benchmark_solver, evaluate_order, summarize_results
from src.matching_cost import compute_cost_matrix


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.matrix = np.arange(25, dtype=float).reshape(5, 5)
        np.fill_diagonal(self.matrix, np.inf)
        self.truth = [0, 1, 2, 3, 4]

    def test_exact_and_open_path_cost(self):
        result = evaluate_order(self.matrix, self.truth, self.truth)
        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["exact_reconstruction"])
        self.assertEqual(result["adjacency_accuracy"], 1)
        self.assertEqual(result["total_cost"], 1 + 7 + 13 + 19)

    def test_directed_adjacency_not_position_accuracy(self):
        rotated = evaluate_order(self.matrix, [2, 3, 4, 0, 1], self.truth)
        self.assertEqual(rotated["adjacency_accuracy"], 0.75)
        self.assertFalse(rotated["exact_reconstruction"])
        reverse = evaluate_order(self.matrix, self.truth[::-1], self.truth)
        self.assertEqual(reverse["adjacency_accuracy"], 0)

    def test_nontrivial_ground_truth(self):
        truth = [1, 3, 0, 4, 2]
        result = evaluate_order(self.matrix, np.array(truth), truth)
        self.assertTrue(result["exact_reconstruction"])

    def test_invalid_orders(self):
        for order in ([0, 0, 2, 3, 4], [0, 1], [-1, 1, 2, 3, 4],
                      [0, 1, 2, 3, 5], [0., 1., 2., 3., 4.],
                      [False, 1, 2, 3, 4], [[0, 1, 2, 3, 4]], None):
            with self.subTest(order=order):
                result = evaluate_order(self.matrix, order, self.truth)
                self.assertEqual(result["status"], "invalid_order")
                self.assertIsNone(result["total_cost"])
                self.assertIsNone(result["adjacency_accuracy"])

    def test_invalid_matrix_and_truth(self):
        for matrix in (np.zeros((2, 3)), np.zeros((1, 1)),
                       np.array([[np.inf, np.nan], [1, np.inf]]),
                       np.array([[np.inf, -1], [1, np.inf]])):
            with self.subTest(matrix=matrix), self.assertRaises(ValueError):
                evaluate_order(matrix, [0, 1], [0, 1])
        with self.assertRaises(ValueError):
            evaluate_order(self.matrix, self.truth, [0] * 5)

    def test_matching_cost_compatibility(self):
        strips = np.array([[[[0., 0., 0.], [1., 1., 1.]]],
                           [[[2., 2., 2.], [3., 3., 3.]]]])
        matrix = compute_cost_matrix(strips)
        self.assertEqual(evaluate_order(matrix, [0, 1], [0, 1])["total_cost"], 3)
        self.assertEqual(evaluate_order(matrix, [1, 0], [0, 1])["total_cost"], 27)

    def run_solver(self, name, **kwargs):
        return benchmark_solver(f"tests.evaluation_solvers:{name}",
                                self.matrix, self.truth, **kwargs)

    def test_worker_success_time_memory_and_json(self):
        result = self.run_solver("identity")
        self.assertEqual(result["status"], "ok", result)
        self.assertGreaterEqual(result["solve_time_s"], 0)
        self.assertGreater(result["peak_rss_mib"], 0)
        self.assertIsNone(result["memory_error"])
        json.dumps(result, allow_nan=False)

    def test_worker_invalid_and_exception(self):
        self.assertEqual(self.run_solver("invalid")["status"], "invalid_order")
        result = self.run_solver("broken")
        self.assertEqual(result["status"], "error")
        self.assertIn("test failure", result["error"])

    def test_timeout(self):
        result = self.run_solver("slow", timeout_s=0.5)
        self.assertEqual(result["status"], "timeout")
        self.assertIsNone(result["solve_time_s"])

    def test_matrix_mutation_isolated(self):
        result = self.run_solver("mutate")
        self.assertEqual(result["total_cost"], 40)
        self.assertEqual(self.matrix[0, 1], 1)

    def test_peak_records_released_allocation(self):
        result = self.run_solver("allocate")
        self.assertEqual(result["status"], "ok")
        self.assertGreater(result["peak_rss_mib"], 64)

    def test_summary_includes_failures(self):
        valid = evaluate_order(self.matrix, self.truth, self.truth)
        valid.update(algorithm="test", solve_time_s=1.0, peak_rss_mib=20.0)
        failure = dict(valid, status="timeout", exact_reconstruction=False,
                       solve_time_s=None, peak_rss_mib=None)
        summary = summarize_results([valid, failure])
        self.assertEqual(summary["n_failed"], 1)
        self.assertEqual(summary["exact_reconstruction_rate"], 0.5)
        self.assertEqual(summary["solve_time_s"]["count"], 1)
        empty = summarize_results([failure])
        self.assertIsNone(empty["total_cost"]["mean"])
        self.assertEqual(empty["exact_reconstruction_rate"], 0)
        with self.assertRaises(ValueError):
            summarize_results([valid, dict(valid, n_strips=6)])


if __name__ == "__main__":
    unittest.main()
