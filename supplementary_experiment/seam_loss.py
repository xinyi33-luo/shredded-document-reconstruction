"""Directed matching costs for aligned RGB strips with levels in [0, 255]."""

import numpy as np


GRADIENT_WEIGHT = 0.5
HUBER_DELTA = 16.0
NEW_LOSSES = ("gradient_ssd", "gradient_huber")


def compute_seam_cost_matrix(strips, loss):
    """Return C[i,j] for strip j to the right of i, with +inf on the diagonal."""
    if loss not in NEW_LOSSES:
        raise ValueError(f"Unknown seam loss: {loss}")
    strips = np.asarray(strips)
    if (strips.ndim != 4 or strips.shape[-1] != 3 or
            strips.shape[0] < 2 or strips.shape[1] < 1 or strips.shape[2] < 2):
        raise ValueError("Expected RGB strips of shape (n>=2, H>=1, w>=2, 3)")

    # Convert before subtracting to avoid unsigned underflow.
    left = strips[:, :, :2, :].astype(np.float64)
    right = strips[:, :, -2:, :].astype(np.float64)
    for boundary in (left, right):
        if not np.isfinite(boundary).all() or np.any((boundary < 0) | (boundary > 255)):
            raise ValueError("Boundary RGB values must be finite and in [0, 255]")
    left_step = left[:, :, 1] - left[:, :, 0]
    right_step = right[:, :, 1] - right[:, :, 0]

    n = len(strips)
    costs = np.empty((n, n), dtype=np.float64)
    for i in range(n):
        jump = left[:, :, 0] - right[i, :, 1]
        residual = jump - 0.5 * (right_step[i] + left_step)
        if loss == "gradient_huber":
            magnitude = np.abs(residual)
            clipped = np.minimum(magnitude, HUBER_DELTA)
            penalty = clipped**2 + 2 * HUBER_DELTA * (magnitude - clipped)
        else:
            penalty = residual**2
        costs[i] = np.sum(
            (1 - GRADIENT_WEIGHT) * jump**2 + GRADIENT_WEIGHT * penalty, axis=(1, 2)
        )

    np.fill_diagonal(costs, np.inf)
    return costs
