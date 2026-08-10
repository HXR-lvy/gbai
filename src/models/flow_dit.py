"""Flow-DiT: conditional flow matching generator for continuous skeletons.

This is Stage 2 of the finalized architecture. It consumes coarse planner
tokens (semantic + kinematic) and language conditioning, and directly
produces a continuous normalized 150D skeleton sequence in 10-20 sampling
steps. High-frequency hand detail is completed here and then constrained by
the MANO-IK refiner.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.hierarchical_tokenizer import (
    bone_length_consistency_loss,
    _masked_jerk_loss,
    _masked_mse,
    _masked_velocity_loss,
)


def flatten_tokenizer_ids(
    ids: torch.Tensor, num_levels: int, codebook_size: int
) -> torch.Tensor:
    """(B, num_levels, N) -> (B, N*num_levels) with per-level offsets."""
    b, levels, n = ids.shape
    offsets = torch.arange(levels, device=ids.device).view(1, levels, 1) * codebook_size
    return (ids + offsets).permute(0, 2, 1).reshape(b, n * levels)


class ConditionEncoder(nn.Module):
    """Embed planner token ids into a fixed-size conditioning vector."""

    def __init__(
        self,
        d_model: int = 384,
        cond_dim: int = 512,
        semantic_size: int = 2048,
        kinematic_size: int = 2048,
        semantic_levels: int = 2,
        kinematic_levels: int = 2,
    ):
        super().__init__()
        self.d_model = d_model
        self.semantic_size = semantic_size
        self.kinematic_size = kinematic_size
        self.semantic_levels = semantic_levels
        self.kinematic_levels = kinematic_levels
        self.embeddings = nn.ModuleDict(
            {
                f"{part}_{level}": nn.Embedding(
                    semantic_size * semantic_levels
                    if level == "semantic"
                    else kinematic_size * kinematic_levels,
                    d_model,
                )
                for part in ["body", "lh", "rh"]
                for level in ["semantic", "kinematic"]
            }
        )
        self.lang_embed = nn.Embedding(2, 32)
        self.project = nn.Sequential(
            nn.Linear(6 * d_model + 32, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

    def forward(
        self,
        plan_ids: Dict[str, Dict[str, torch.Tensor]],
        language: str = "ASL",
    ) -> torch.Tensor:
        vectors = []
        device = next(self.parameters()).device
        batch = 1
        for part in ["body", "lh", "rh"]:
            for level, size, levels in [
                ("semantic", self.semantic_size, self.semantic_levels),
                ("kinematic", self.kinematic_size, self.kinematic_levels),
            ]:
                ids = plan_ids[part][level]
                if ids is not None and ids.numel() > 0:
                    batch = ids.size(0)
                    break
        for part in ["body", "lh", "rh"]:
            for level, size, levels in [
                ("semantic", self.semantic_size, self.semantic_levels),
                ("kinematic", self.kinematic_size, self.kinematic_levels),
            ]:
                key = f"{part}_{level}"
                ids = plan_ids[part][level]
                if ids is None or ids.numel() == 0:
                    vectors.append(torch.zeros(batch, self.d_model, device=device))
                    continue
                tokens = flatten_tokenizer_ids(ids, levels, size)
                vectors.append(self.embeddings[key](tokens).mean(dim=1))
        if isinstance(language, str):
            lang_codes = [language] * batch
        else:
            lang_codes = list(language)
        lang_t = torch.tensor(
            [0 if code.upper() == "ASL" else 1 for code in lang_codes],
            dtype=torch.long,
            device=device,
        )
        vectors.append(self.lang_embed(lang_t))
        return self.project(torch.cat(vectors, dim=-1))


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device).float() / half
        )
        args = t.unsqueeze(-1) * freqs
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class DiTBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h, _ = self.self_attn(h, h, h, need_weights=False)
        x = x + h
        h = self.norm2(x)
        h, _ = self.cross_attn(
            h, cond.unsqueeze(1), cond.unsqueeze(1), need_weights=False
        )
        x = x + h
        x = x + self.ffn(self.norm3(x))
        return x


class FlowDiT(nn.Module):
    def __init__(
        self,
        pose_dim: int = 150,
        d_model: int = 384,
        n_heads: int = 8,
        n_layers: int = 8,
        dropout: float = 0.1,
        cond_dim: int = 512,
        semantic_size: int = 2048,
        kinematic_size: int = 2048,
        semantic_levels: int = 2,
        kinematic_levels: int = 2,
    ):
        super().__init__()
        self.pose_dim = pose_dim
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.dropout = dropout
        self.cond_dim = cond_dim
        self.semantic_size = semantic_size
        self.kinematic_size = kinematic_size
        self.semantic_levels = semantic_levels
        self.kinematic_levels = kinematic_levels

        self.condition_encoder = ConditionEncoder(
            d_model=d_model,
            cond_dim=cond_dim,
            semantic_size=semantic_size,
            kinematic_size=kinematic_size,
            semantic_levels=semantic_levels,
            kinematic_levels=kinematic_levels,
        )
        self.input_proj = nn.Linear(pose_dim, d_model)
        self.cond_proj = nn.Linear(cond_dim, d_model)
        self.time_embed = SinusoidalTimeEmbedding(d_model)
        self.time_proj = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.SiLU(),
            nn.Linear(d_model * 4, d_model),
        )
        self.blocks = nn.ModuleList(
            [DiTBlock(d_model, n_heads, dropout) for _ in range(n_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, pose_dim)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        """x: (B, T, pose_dim), t: (B,), cond: (B, cond_dim)."""
        h = self.input_proj(x) + self.time_proj(self.time_embed(t)).unsqueeze(1)
        cond = self.cond_proj(cond)
        for block in self.blocks:
            h = block(h, cond)
        return self.out_proj(self.norm(h))

    def save(self, path: str | Path, extra: Optional[dict] = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "flow_dit_state": self.state_dict(),
            "config": {
                "pose_dim": self.pose_dim,
                "d_model": self.d_model,
                "n_heads": self.n_heads,
                "n_layers": self.n_layers,
                "dropout": self.dropout,
                "cond_dim": self.cond_dim,
                "semantic_size": self.semantic_size,
                "kinematic_size": self.kinematic_size,
                "semantic_levels": self.semantic_levels,
                "kinematic_levels": self.kinematic_levels,
            },
        }
        if extra:
            state.update(extra)
        torch.save(state, path)

    @classmethod
    def from_checkpoint(
        cls, path: str | Path, device: Optional[str] = None
    ) -> "FlowDiT":
        path = Path(path)
        ckpt = torch.load(path, map_location=device or "cpu", weights_only=False)
        cfg = ckpt["config"]
        model = cls(
            pose_dim=cfg.get("pose_dim", 150),
            d_model=cfg.get("d_model", 384),
            n_heads=cfg.get("n_heads", 8),
            n_layers=cfg.get("n_layers", 8),
            dropout=cfg.get("dropout", 0.1),
            cond_dim=cfg.get("cond_dim", 512),
            semantic_size=cfg.get("semantic_size", 2048),
            kinematic_size=cfg.get("kinematic_size", 2048),
            semantic_levels=cfg.get("semantic_levels", 2),
            kinematic_levels=cfg.get("kinematic_levels", 2),
        )
        model.load_state_dict(ckpt["flow_dit_state"])
        model.eval()
        return model


def flow_matching_loss(
    model: FlowDiT,
    x1: torch.Tensor,
    cond: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    velocity_weight: float = 0.05,
    jerk_weight: float = 0.1,
    bone_weight: float = 0.2,
    sigma_min: float = 0.001,
) -> Dict[str, torch.Tensor]:
    """Train velocity prediction with pose-quality regularizers."""
    b, t, _ = x1.shape
    t_rand = torch.rand(b, device=x1.device)
    x0 = torch.randn_like(x1)
    x_t = (1.0 - t_rand[:, None, None]) * x0 + t_rand[:, None, None] * x1
    target = x1 - x0
    pred = model(x_t, t_rand, cond)
    velocity = _masked_mse(pred, target, mask)
    x1_hat = x_t + (1.0 - t_rand[:, None, None]) * pred
    pose_loss = _masked_mse(x1_hat, x1, mask)
    velocity_reg = velocity_weight * _masked_velocity_loss(x1_hat, x1, mask)
    jerk = jerk_weight * _masked_jerk_loss(x1_hat, x1, mask)
    bones = bone_weight * bone_length_consistency_loss(x1_hat, mask)
    total = velocity + pose_loss + velocity_reg + jerk + bones
    return {
        "total": total,
        "velocity": velocity,
        "pose": pose_loss,
        "velocity_reg": velocity_reg,
        "jerk": jerk,
        "bone": bones,
    }


@torch.no_grad()
def sample_flow_matching(
    model: FlowDiT,
    cond: torch.Tensor,
    num_frames: int,
    steps: int = 16,
    sigma_min: float = 0.001,
) -> torch.Tensor:
    """Euler integration of the learned velocity field."""
    model.eval()
    device = next(model.parameters()).device
    x = torch.randn(1, num_frames, model.pose_dim, device=device)
    dt = 1.0 / steps
    for i in range(steps):
        t = torch.full((1,), (i + 1) * dt, device=device)
        v = model(x, t, cond)
        x = x + v * dt
    return x
