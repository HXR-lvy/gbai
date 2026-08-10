"""Lightweight GRPO components used by the RL alignment stage.

The full rollout loop lives in scripts/train_grpo.py; this module only
contains the group-relative advantage computation and the policy loss with
the KL penalty. It is intentionally dependency-free so it can be unit-tested
without installing TRL.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn.functional as F


def group_advantages(
    rewards: torch.Tensor, mask: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Normalize rewards within each row (group) -> advantages."""
    if mask is None:
        mean = rewards.mean(dim=-1, keepdim=True)
        std = rewards.std(dim=-1, keepdim=True).clamp(min=1e-6)
        return (rewards - mean) / std
    flat_mask = mask.float()
    denom = flat_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
    mean = (rewards * flat_mask).sum(dim=-1, keepdim=True) / denom
    var = ((rewards - mean) ** 2 * flat_mask).sum(dim=-1, keepdim=True) / denom
    std = var.clamp(min=1e-6).sqrt()
    return (rewards - mean) / std * flat_mask


def grpo_loss(
    logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    beta: float = 0.04,
) -> torch.Tensor:
    """Group-relative policy loss with a fixed-reference KL penalty."""
    ratio = (logprobs - ref_logprobs).exp()
    if mask is None:
        policy = -(ratio * advantages).mean()
        kl = ((ref_logprobs - logprobs) * (logprobs.exp() / ref_logprobs.exp() - 1)).mean()
        return policy + beta * kl
    flat_mask = mask.float()
    policy = -(ratio * advantages * flat_mask).sum() / flat_mask.sum().clamp(min=1.0)
    kl = (
        ((ref_logprobs - logprobs) * (logprobs.exp() / ref_logprobs.exp() - 1)) * flat_mask
    ).sum() / flat_mask.sum().clamp(min=1.0)
    return policy + beta * kl


def token_mask_from_lengths(lengths: Sequence[int], max_len: int) -> torch.Tensor:
    """Build a (B, max_len) boolean mask from per-sequence lengths."""
    b = len(lengths)
    arange = torch.arange(max_len).unsqueeze(0).expand(b, -1)
    return arange < torch.tensor(lengths).unsqueeze(1)
