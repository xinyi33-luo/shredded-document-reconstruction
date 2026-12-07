import unittest

import numpy as np

from src.greedy import solve
from src.matching_cost import compute_cost_matrix
from supplementary_experiment.seam_loss import NEW_LOSSES, compute_seam_cost_matrix


def rgb_strips(rows):
    return np.repeat(np.array(rows, dtype=np.uint8)[:, None, :, None], 3, axis=-1)


class SeamLossTest(unittest.TestCase):
    def test_linear_ramp_distinguishes_equal_ssd_edges(self):
        strips = rgb_strips([[0, 20], [40, 60], [40, 40]])
        baseline = compute_cost_matrix(strips.astype(float))
        self.assertEqual(baseline[0, 1], baseline[0, 2])
        for loss in NEW_LOSSES:
            with self.subTest(loss=loss):
                matrix = compute_seam_cost_matrix(strips, loss)
                self.assertEqual(matrix.shape, (3, 3))
                self.assertTrue(np.isposinf(matrix.diagonal()).all())
                self.assertEqual(matrix[0, 1], 600.0)
                self.assertEqual(matrix[0, 2], 750.0)
                self.assertGreater(matrix[1, 0], matrix[0, 1])

    def test_flat_and_high_contrast_values(self):
        flat = np.full((2, 3, 2, 3), 200, dtype=np.uint8)
        contrast = rgb_strips([[255, 0], [255, 0]])
        for loss in NEW_LOSSES:
            matrix = compute_seam_cost_matrix(flat, loss)
            self.assertEqual(matrix[0, 1], 0)
            matrix = compute_seam_cost_matrix(contrast, loss)
            penalty = 510**2 if loss == "gradient_ssd" else 2 * 16 * 510 - 16**2
            self.assertEqual(matrix[0, 1], 1.5 * (255**2 + penalty))
            self.assertEqual(matrix[1, 0], matrix[0, 1])

    def test_reconstruct_shuffled_linear_ramp(self):
        strips = rgb_strips([[40, 60], [80, 100], [0, 20]])
        for loss in NEW_LOSSES:
            self.assertEqual(solve(compute_seam_cost_matrix(strips, loss)), [2, 0, 1])

    def test_invalid_inputs(self):
        for strips in (
            np.zeros((2, 1, 1, 3)),
            np.zeros((2, 1, 2, 1)),
            np.zeros((1, 1, 2, 3)),
            np.full((2, 1, 2, 3), np.nan),
            np.full((2, 1, 2, 3), np.inf),
            np.full((2, 1, 2, 3), 256),
        ):
            with self.assertRaises(ValueError):
                compute_seam_cost_matrix(strips, NEW_LOSSES[0])
        with self.assertRaises(ValueError):
            compute_seam_cost_matrix(rgb_strips([[0, 1], [2, 3]]), "unknown")
