"""DiffusionTransformer backbone for sign language pose generation."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn


class SinusoidalPosEmb(nn.Module):
    """Sinusoidal timestep embedding."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """t: (B,) or (B, 1)"""
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t.float() * emb.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros(emb.size(0), 1, device=device)], dim=-1)
        return emb


class TimestepMLP(nn.Module):
    """MLP to project timestep embedding to d_model."""

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DiffusionTransformerBlock(nn.Module):
    """Single transformer block: self-attn on pose frames + cross-attn to text."""

    def __init__(
        self,
        d_model: int = 512,
        nhead: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.cross_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        pose_tokens: torch.Tensor,
        text_tokens: torch.Tensor,
        pose_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """pose_tokens: (B, T_p, d_model), text_tokens: (B, T_t, d_model)"""
        # Self-attention on pose frames
        key_padding = ~pose_mask if pose_mask is not None else None
        attn_out, _ = self.self_attn(
            pose_tokens, pose_tokens, pose_tokens,
            key_padding_mask=key_padding,
            need_weights=False,
        )
        pose_tokens = self.norm1(pose_tokens + self.dropout(attn_out))

        # Cross-attention to text
        text_key_padding = ~text_mask if text_mask is not None else None
        attn_out, _ = self.cross_attn(
            pose_tokens, text_tokens, text_tokens,
            key_padding_mask=text_key_padding,
            need_weights=False,
        )
        pose_tokens = self.norm2(pose_tokens + self.dropout(attn_out))

        # FFN
        pose_tokens = self.norm3(pose_tokens + self.ffn(pose_tokens))
        return pose_tokens


class DiffusionTransformer(nn.Module):
    """Transformer-based diffusion denoiser for sign language pose sequences.

    Takes noisy pose frames + timestep + text conditioning and predicts the noise.
    """

    def __init__(
        self,
        pose_dim: int = 150,
        text_dim: int = 384,
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.pose_dim = pose_dim
        self.d_model = d_model

        # Pose input projection (150 + counter=1 鈫?d_model)
        self.pose_proj = nn.Linear(pose_dim + 1, d_model)

        # Text projection (same or different dim 鈫?d_model)
        self.text_proj = nn.Linear(text_dim, d_model)
        # Pooled text summary injected into every pose frame (cannot be ignored)
        self.text_summary_proj = nn.Sequential(
            nn.Linear(text_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        # Timestep embedding
        self.time_emb = SinusoidalPosEmb(d_model)
        self.time_mlp = TimestepMLP(d_model, d_model)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            DiffusionTransformerBlock(d_model, nhead, dim_feedforward, dropout)
            for _ in range(num_layers)
        ])

        # Output projection (d_model 鈫?pose_dim + 1)
        self.out_proj = nn.Linear(d_model, pose_dim)

    def forward(
        self,
        noisy_pose: torch.Tensor,
        timestep: torch.Tensor,
        text_emb: torch.Tensor,
        pose_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict the noise added to the pose sequence.

        Args:
            noisy_pose: (B, T, pose_dim+1) 鈥?includes counter in last dim
            timestep: (B,)
            text_emb: (B, T_text, text_dim)
            pose_mask: (B, T) 鈥?True for valid frames
            text_mask: (B, T_text) 鈥?True for valid tokens

        Returns:
            noise_pred: (B, T, pose_dim+1)
        """
        # Project inputs
        pose_tokens = self.pose_proj(noisy_pose)  # (B, T, d_model)
        text_tokens = self.text_proj(text_emb)     # (B, T_text, d_model)

        # Pooled text summary, injected into every frame (cannot be ignored)
        if text_mask is not None:
            mask = text_mask.unsqueeze(-1).float()
            text_summary = (text_emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        else:
            text_summary = text_emb.mean(dim=1)
        pose_tokens = pose_tokens + self.text_summary_proj(text_summary).unsqueeze(1)

        # Add timestep embedding to each pose frame
        t_emb = self.time_mlp(self.time_emb(timestep))  # (B, d_model)
        pose_tokens = pose_tokens + t_emb.unsqueeze(1)

        # Transformer blocks
        for block in self.blocks:
            pose_tokens = block(pose_tokens, text_tokens, pose_mask, text_mask)

        # Project to output
        noise_pred = self.out_proj(pose_tokens)

        return noise_pred
