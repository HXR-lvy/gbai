"""Acceptance metrics for sign language generation quality."""

from __future__ import annotations

from typing import Dict, List

import numpy as np


def _resample(seq: np.ndarray, length: int) -> np.ndarray:
    t = seq.shape[0]
    if t == length:
        return seq
    x_old = np.linspace(0, 1, t)
    x_new = np.linspace(0, 1, length)
    return np.stack(
        [np.interp(x_new, x_old, seq[:, i]) for i in range(seq.shape[1])],
        axis=1,
    )


def text_conditioning_distance(poses: List[np.ndarray]) -> float:
    """Mean pairwise normalized L2 distance between generated sequences."""
    if len(poses) < 2:
        return 0.0
    length = min(p.shape[0] for p in poses)
    resized = [_resample(p[:, :150], length) for p in poses]
    dists = []
    for i in range(len(resized)):
        for j in range(i + 1, len(resized)):
            dists.append(float(np.linalg.norm(resized[i] - resized[j]) / length))
    return float(np.mean(dists))


def motion_stats(pose: np.ndarray) -> Dict[str, float]:
    if pose.shape[0] < 3:
        return {"motion": 0.0, "jitter": 0.0}
    diff = np.abs(np.diff(pose[:, :150], axis=0))
    accel = np.abs(pose[2:, :150] - 2 * pose[1:-1, :150] + pose[:-2, :150])
    return {
        "motion": float(diff.mean()),
        "jitter": float(accel.mean()),
    }


def hand_quality(pose: np.ndarray) -> Dict[str, float]:
    lh = pose[:, 24:87]
    rh = pose[:, 87:150]
    finite = float(np.isfinite(pose[:, :150]).mean())
    return {
        "lh_variance": float(np.nanvar(lh) if np.isfinite(lh).all() else 0.0),
        "rh_variance": float(np.nanvar(rh) if np.isfinite(rh).all() else 0.0),
        "finite_ratio": finite,
    }


def value_range(pose: np.ndarray) -> Dict[str, float]:
    finite = pose[:, :150][np.isfinite(pose[:, :150])]
    return {
        "min": float(finite.min()) if finite.size else float("nan"),
        "max": float(finite.max()) if finite.size else float("nan"),
        "std": float(finite.std()) if finite.size else float("nan"),
    }


def summarize_generation(
    pred: np.ndarray,
    gt: np.ndarray,
    vlm_score: float = 0.0,
) -> Dict[str, float]:
    m_pred = motion_stats(pred)
    m_gt = motion_stats(gt)
    h = hand_quality(pred)
    r = value_range(pred)
    summary = {
        "vlm_score": float(vlm_score),
        "pred_motion": m_pred["motion"],
        "gt_motion": m_gt["motion"],
        "pred_jitter": m_pred["jitter"],
        "gt_jitter": m_gt["jitter"],
        "lh_variance": h["lh_variance"],
        "rh_variance": h["rh_variance"],
        "finite_ratio": h["finite_ratio"],
        "min": r["min"],
        "max": r["max"],
        "std": r["std"],
    }
    return summary
