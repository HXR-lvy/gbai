"""Loss functions for SignLLM training (MSE baseline + RL/PLC stubs)."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn


def pose_mse_loss(
    pred_poses: torch.Tensor,
    tgt_poses: torch.Tensor,
    tgt_lengths: torch.Tensor,
    counter_weight: float = 0.1,
    pred_counters: Optional[torch.Tensor] = None,
    tgt_counters: Optional[torch.Tensor] = None,
    pose_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    batch_size, max_len, frame_dim = tgt_poses.shape
    mask = torch.zeros(batch_size, max_len, 1, device=tgt_poses.device, dtype=tgt_poses.dtype)
    for index in range(batch_size):
        length = int(tgt_lengths[index].item())
        mask[index, :length, 0] = 1.0

    pose_diff = (pred_poses - tgt_poses) ** 2
    if pose_weights is not None:
        w = pose_weights.to(pose_diff.device).view(1, 1, -1)
        pose_diff = pose_diff * w
    pose_loss = (pose_diff * mask).sum() / (mask.sum() * max(pose_weights.sum().item(), 1) if pose_weights is not None else mask.sum() * frame_dim)

    if pred_counters is None or tgt_counters is None or counter_weight <= 0:
        return pose_loss

    counter_diff = (pred_counters - tgt_counters) ** 2
    counter_loss = (counter_diff * mask).sum() / mask.sum()
    return pose_loss + counter_weight * counter_loss


class RLLoss(nn.Module):
    """
    Reinforcement-learning style loss stub (SignLLM Sec. 4.4).

    Reward r = negative MSE; reweight per-sample loss by normalized rewards.
    Wire into train_signllm.py via --use_rl_loss when ready.
    """

    def __init__(self, eta: float = 1.0):
        super().__init__()
        self.eta = eta

    def forward(
        self,
        per_sample_mse: torch.Tensor,
        rewards: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if rewards is None:
            rewards = -per_sample_mse
        weights = torch.softmax(rewards * self.eta, dim=0)
        return (weights * per_sample_mse).sum()


class PriorityLearningChannel(nn.Module):
    """
    Priority Learning Channel stub (SignLLM Sec. 4.4).

    Filters low-reward batches before backward pass.
    """

    def __init__(self, reward_threshold: float = 0.5):
        super().__init__()
        self.reward_threshold = reward_threshold

    def should_skip_batch(self, rewards: torch.Tensor) -> bool:
        normalized = rewards / rewards.max().clamp(min=1e-6)
        return normalized.mean().item() < self.reward_threshold


def compute_batch_rewards(
    pred_poses: torch.Tensor,
    tgt_poses: torch.Tensor,
    tgt_lengths: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-sample MSE and negative-MSE reward."""
    batch_size = pred_poses.size(0)
    per_sample = torch.zeros(batch_size, device=pred_poses.device)
    for index in range(batch_size):
        length = int(tgt_lengths[index].item())
        diff = (pred_poses[index, :length] - tgt_poses[index, :length]) ** 2
        per_sample[index] = diff.mean()
    return per_sample, -per_sample
