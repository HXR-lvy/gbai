"""Multi-objective rewards for the GRPO alignment stage.

R_total = w_sem * R_sem + w_phys * R_phys + w_hand * R_hand

R_sem  comes from a sign-language recognition model when available; without
       one the caller can inject an evaluator or a default baseline is used.
R_phys penalizes bone-length variance and jerk.
R_hand  penalizes hand bone-length variance and non-finite keypoints.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np
import torch

from src.models.hierarchical_tokenizer import BONE_CONNECTIONS, PART_SLICES


def bone_length_variance(pose: np.ndarray) -> float:
    if pose.shape[0] < 2:
        return 0.0
    values = []
    for name, sl in PART_SLICES.items():
        part = pose[:, sl].reshape(pose.shape[0], -1, 3)
        for a, b in BONE_CONNECTIONS[name]:
            lengths = np.linalg.norm(part[:, a] - part[:, b], axis=-1)
            values.append(float(np.var(lengths)))
    return float(np.mean(values)) if values else 0.0


def jerk_score(pose: np.ndarray) -> float:
    if pose.shape[0] < 4:
        return 0.0
    jerk = pose[3:, :150] - 3 * pose[2:-1, :150] + 3 * pose[1:-2, :150] - pose[:-3, :150]
    return float(np.abs(jerk).mean())


def physical_reward(pose: np.ndarray) -> float:
    bone = bone_length_variance(pose)
    jerk = jerk_score(pose)
    return float(np.exp(-2.0 * (bone + jerk)))


def hand_reward(pose: np.ndarray) -> float:
    finite = float(np.isfinite(pose[:, 24:150]).mean())
    bone = 0.0
    for name in ("lh", "rh"):
        part = pose[:, PART_SLICES[name]].reshape(pose.shape[0], -1, 3)
        for a, b in BONE_CONNECTIONS[name]:
            lengths = np.linalg.norm(part[:, a] - part[:, b], axis=-1)
            bone += float(np.var(lengths))
    return float(np.exp(-3.0 * (bone / 2.0 + (1.0 - finite))))


def semantic_reward(
    text: str,
    pose: np.ndarray,
    evaluator: Optional[Callable[[np.ndarray, str], float]] = None,
) -> float:
    if evaluator is not None:
        try:
            return float(evaluator(pose, text))
        except Exception:
            return 0.0
    # Conservative fallback: no recognition model yet means no learned signal.
    return 0.5


def compute_total_reward(
    text: str,
    pose: np.ndarray,
    weights: Optional[Dict[str, float]] = None,
    evaluator: Optional[Callable[[np.ndarray, str], float]] = None,
) -> Dict[str, float]:
    weights = weights or {"semantic": 0.4, "physical": 0.3, "hand": 0.3}
    sem = semantic_reward(text, pose, evaluator)
    phys = physical_reward(pose)
    hand = hand_reward(pose)
    total = (
        weights.get("semantic", 0.4) * sem
        + weights.get("physical", 0.3) * phys
        + weights.get("hand", 0.3) * hand
    )
    return {
        "total": float(total),
        "semantic": sem,
        "physical": phys,
        "hand": hand,
    }
