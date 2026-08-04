"""Quantitative metrics for sign language pose generation."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch


def compute_mse(
    pred: np.ndarray,
    target: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> float:
    """Mean squared error between predicted and target pose sequences.

    Args:
        pred: (T, D) predicted pose array.
        target: (T, D) ground truth pose array.
        mask: Optional (T,) boolean mask.

    Returns:
        Scalar MSE.
    """
    min_len = min(pred.shape[0], target.shape[0])
    pred = pred[:min_len]
    target = target[:min_len]
    diff = (pred - target) ** 2
    if mask is not None:
        mask = mask[:min_len]
        diff = diff * mask[:, None]
        denom = mask.sum() * diff.shape[1]
    else:
        denom = diff.size
    return float(diff.sum() / max(denom, 1))


def compute_dtw_distance(
    pred: np.ndarray,
    target: np.ndarray,
    subsample: int = 1,
) -> float:
    """Approximate DTW distance (subsampled for speed).

    Args:
        pred: (T1, D) predicted pose.
        target: (T2, D) ground truth pose.
        subsample: Take every Nth frame.

    Returns:
        Normalized DTW distance.
    """
    from scipy.spatial.distance import cdist

    p = pred[::subsample]
    t = target[::subsample]

    if p.shape[0] == 0 or t.shape[0] == 0:
        return float("inf")

    dist = cdist(p, t, metric="euclidean")
    N, M = dist.shape

    # Dynamic programming
    dtw = np.full((N + 1, M + 1), float("inf"))
    dtw[0, 0] = 0

    for i in range(1, N + 1):
        for j in range(1, M + 1):
            dtw[i, j] = dist[i - 1, j - 1] + min(
                dtw[i - 1, j],
                dtw[i, j - 1],
                dtw[i - 1, j - 1],
            )

    return float(dtw[N, M]) / (N + M)
