"""Spatio-temporal hierarchical RVQ-VAE sign tokenizer.

Implements the Stage-1 tokenizer from the finalized SOTA architecture:

    Level 1 (Semantic)     : 8x temporal downsample, coarse body/arm motion.
    Level 2 (Kinematic)    : 4x temporal downsample, forearm/wrist kinematics.
    Level 3 (Articulatory) : 1x temporal resolution, hand high-frequency detail.

Each level is a residual vector quantizer trained with reconstruction,
velocity/jerk, and bone-length consistency losses so Prompt2Sign's noisy
automated poses do not get memorized verbatim.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


PART_SLICES = {
    "body": slice(0, 24),
    "lh": slice(24, 87),
    "rh": slice(87, 150),
}

BODY_BONES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (1, 5),
    (5, 6),
    (6, 7),
]

HAND_BONES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
]

BONE_CONNECTIONS = {
    "body": BODY_BONES,
    "lh": HAND_BONES,
    "rh": HAND_BONES,
}


class ResidualVectorQuantizer(nn.Module):
    """Residual finite scalar quantizer.

    Replaces learned EMA codebooks with FSQ levels, so the tokenizer cannot
    collapse into a handful of codes. Each RVQ level quantizes a low-dim
    projection of the residual, then projects the quantized value back into
    the decoder space. The public interface stays the same as a codebook
    quantizer: forward returns (z_q, ids, loss) and ids_to_latent recovers
    the quantized latent.
    """

    def __init__(
        self,
        codebook_size: int,
        code_dim: int,
        num_levels: int = 2,
        ema_decay: float = 0.99,
        commitment_cost: float = 0.25,
    ):
        super().__init__()
        self.codebook_size = codebook_size
        self.code_dim = code_dim
        self.num_levels = num_levels
        self.ema_decay = ema_decay
        self.commitment_cost = commitment_cost
        levels = {
            64: (8, 8),
            128: (8, 8, 2),
            256: (8, 8, 4),
            512: (8, 8, 8),
            1024: (8, 8, 8, 2),
            2048: (8, 8, 8, 4),
        }.get(codebook_size, (8, 8, 8, 4))
        self.levels = tuple(int(x) for x in levels)
        self.fsq_dim = len(self.levels)
        self.proj = nn.ModuleList(
            [nn.Linear(code_dim, self.fsq_dim) for _ in range(num_levels)]
        )
        self.post_proj = nn.ModuleList(
            [nn.Linear(self.fsq_dim, code_dim) for _ in range(num_levels)]
        )
        half = torch.tensor(self.levels, dtype=torch.float32) / 2.0
        self.register_buffer("half_levels", half)
        offsets = []
        acc = 1
        for level in reversed(self.levels):
            offsets.append(acc)
            acc *= level
        offsets.reverse()
        self.register_buffer("_offsets", torch.tensor(offsets, dtype=torch.long))

    def _ids_from_idx(self, idx: torch.Tensor) -> torch.Tensor:
        return (idx * self._offsets).sum(dim=-1)

    def _idx_from_ids(self, ids: torch.Tensor) -> torch.Tensor:
        parts = []
        for i, level in enumerate(self.levels):
            parts.append((ids // self._offsets[i]) % level)
        return torch.stack(parts, dim=-1)

    def forward(self, z: torch.Tensor):
        """z: (B, C, N) -> quantized (B, C, N), ids (B, num_levels, N), loss."""
        b, c, n = z.shape
        zf = z.permute(0, 2, 1).reshape(-1, c)
        residual = zf
        quantized_total = torch.zeros_like(zf)
        id_list = []
        for level in range(self.num_levels):
            v = self.proj[level](residual)
            y = torch.tanh(v) * self.half_levels
            y_q = torch.round(y).clamp(-self.half_levels, self.half_levels)
            y_ste = y + (y_q - y).detach()
            levels_t = torch.as_tensor(self.levels, device=y.device) - 1
            raw = y_q + self.half_levels
            idx = torch.minimum(
                torch.maximum(raw, torch.zeros_like(raw)), levels_t
            ).long()
            ids = self._ids_from_idx(idx)
            z_q_level = self.post_proj[level](y_ste)
            quantized_total = quantized_total + z_q_level
            residual = residual - z_q_level.detach()
            id_list.append(ids.view(b, n))
        ids = torch.stack(id_list, dim=1)
        z_q = quantized_total.view(b, n, c).permute(0, 2, 1)
        return z_q, ids, z.new_zeros(())

    def ids_to_latent(self, ids: torch.Tensor) -> torch.Tensor:
        """ids: (B, num_levels, N) -> (B, C, N)."""
        b, levels, n = ids.shape
        latent = torch.zeros(b, n, self.code_dim, device=ids.device)
        for level in range(levels):
            idx = self._idx_from_ids(ids[:, level])
            y_q = idx.float() - self.half_levels
            latent = latent + self.post_proj[level](y_q)
        return latent.transpose(1, 2)


class ConvResBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(dim, dim, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(dim, dim, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class TemporalStage(nn.Module):
    """Single temporal-resolution VQ stage for one skeleton part."""

    def __init__(
        self,
        input_dim: int,
        code_dim: int = 128,
        hidden: int = 256,
        downsample: int = 8,
        codebook_size: int = 2048,
        num_levels: int = 2,
        ema_decay: float = 0.99,
        commitment_cost: float = 0.25,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.code_dim = code_dim
        self.hidden = hidden
        self.downsample = downsample
        self.codebook_size = codebook_size
        self.num_levels = num_levels
        self.ema_decay = ema_decay
        self.commitment_cost = commitment_cost

        n_strides = max(0, int(round(math.log2(downsample)))) if downsample > 1 else 0
        encoder = []
        in_ch = input_dim
        for i in range(3):
            stride = 2 if i < n_strides else 1
            kernel = 4 if stride == 2 else 3
            padding = (kernel - 1) // 2
            encoder.append(
                nn.Conv1d(in_ch, hidden, kernel_size=kernel, stride=stride, padding=padding)
            )
            encoder.append(nn.SiLU())
            encoder.append(ConvResBlock(hidden))
            in_ch = hidden
        self.encoder = nn.Sequential(*encoder)
        self.proj = nn.Conv1d(hidden, code_dim, 1)
        self.quantizer = ResidualVectorQuantizer(
            codebook_size,
            code_dim,
            num_levels=num_levels,
            ema_decay=ema_decay,
            commitment_cost=commitment_cost,
        )
        self.dec_proj = nn.Conv1d(code_dim, hidden, 1)
        decoder = []
        for _ in range(3):
            decoder.append(ConvResBlock(hidden))
        self.decoder = nn.Sequential(*decoder)
        self.out = nn.Conv1d(hidden, input_dim, 1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D) -> latent (B, C, N)."""
        h = self.encoder(x.transpose(1, 2))
        return self.proj(h)

    def decode(self, z_q: torch.Tensor, target_len: int) -> torch.Tensor:
        """z_q: (B, C, N) -> (B, target_len, D)."""
        h = self.decoder(self.dec_proj(z_q))
        if h.size(2) != target_len:
            h = F.interpolate(h, size=target_len, mode="linear", align_corners=False)
        return self.out(h).transpose(1, 2)

    def forward(self, x: torch.Tensor, target_len: Optional[int] = None):
        target_len = target_len or x.size(1)
        z = self.encode(x)
        z_q, ids, vq_loss = self.quantizer(z)
        rec = self.decode(z_q, target_len)
        return rec, ids, vq_loss

    def decode_ids(self, ids: torch.Tensor, target_len: int) -> torch.Tensor:
        z_q = self.quantizer.ids_to_latent(ids)
        return self.decode(z_q, target_len)


class HierarchicalPartModel(nn.Module):
    """Residual hierarchy: semantic -> kinematic -> articulatory."""

    def __init__(
        self,
        part_dim: int,
        code_dim: int = 128,
        hidden: int = 256,
        semantic_codebook_size: int = 2048,
        kinematic_codebook_size: int = 2048,
        articulatory_codebook_size: int = 2048,
        semantic_levels: int = 2,
        kinematic_levels: int = 2,
        articulatory_levels: int = 1,
        ema_decay: float = 0.99,
        commitment_cost: float = 0.25,
    ):
        super().__init__()
        self.stages = nn.ModuleDict(
            {
                "semantic": TemporalStage(
                    part_dim,
                    code_dim,
                    hidden,
                    downsample=8,
                    codebook_size=semantic_codebook_size,
                    num_levels=semantic_levels,
                    ema_decay=ema_decay,
                    commitment_cost=commitment_cost,
                ),
                "kinematic": TemporalStage(
                    part_dim,
                    code_dim,
                    hidden,
                    downsample=4,
                    codebook_size=kinematic_codebook_size,
                    num_levels=kinematic_levels,
                    ema_decay=ema_decay,
                    commitment_cost=commitment_cost,
                ),
                "articulatory": TemporalStage(
                    part_dim,
                    code_dim,
                    hidden,
                    downsample=1,
                    codebook_size=articulatory_codebook_size,
                    num_levels=articulatory_levels,
                    ema_decay=ema_decay,
                    commitment_cost=commitment_cost,
                ),
            }
        )

    def forward(
        self, x: torch.Tensor, active_stages=None
    ):
        """x: (B, T, part_dim) -> rec, ids dict, vq loss."""
        if active_stages is None:
            active_stages = ("semantic", "kinematic", "articulatory")
        active_stages = set(active_stages)
        vq = x.new_zeros(())
        if "semantic" in active_stages:
            coarse, ids_semantic, vq1 = self.stages["semantic"](x)
            vq = vq + vq1
        else:
            with torch.no_grad():
                coarse, ids_semantic, _ = self.stages["semantic"](x)
        rec = coarse
        ids = {"semantic": ids_semantic, "kinematic": None, "articulatory": None}
        if "kinematic" in active_stages:
            residual2 = x - rec.detach()
            mid, ids_kinematic, vq2 = self.stages["kinematic"](residual2)
            rec = rec + mid
            ids["kinematic"] = ids_kinematic
            vq = vq + vq2
        elif "articulatory" in active_stages:
            with torch.no_grad():
                mid, ids_kinematic, _ = self.stages["kinematic"](
                    x - rec.detach()
                )
            rec = rec + mid
            ids["kinematic"] = ids_kinematic
        if "articulatory" in active_stages:
            residual3 = x - rec.detach()
            fine, ids_articulatory, vq3 = self.stages["articulatory"](residual3)
            rec = rec + fine
            ids["articulatory"] = ids_articulatory
            vq = vq + vq3
        return rec, ids, vq

    def encode(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        with torch.no_grad():
            _, ids, _ = self.forward(x)
        return ids

    def decode(
        self, ids: Dict[str, torch.Tensor], num_frames: int
    ) -> torch.Tensor:
        coarse = self.stages["semantic"].decode_ids(ids["semantic"], num_frames)
        mid = self.stages["kinematic"].decode_ids(ids["kinematic"], num_frames)
        fine = self.stages["articulatory"].decode_ids(ids["articulatory"], num_frames)
        return coarse + mid + fine


def _masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    if mask is None:
        return F.mse_loss(pred, target)
    flat = mask.unsqueeze(-1).float()
    return ((pred - target) ** 2 * flat).sum() / flat.sum().clamp(min=1.0)


def _masked_velocity_loss(
    pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor]
) -> torch.Tensor:
    if pred.size(1) < 2:
        return pred.new_zeros(())
    vel_pred = pred[:, 1:] - pred[:, :-1]
    vel_target = target[:, 1:] - target[:, :-1]
    if mask is None:
        return F.mse_loss(vel_pred, vel_target)
    flat = mask[:, 1:].unsqueeze(-1).float()
    return ((vel_pred - vel_target) ** 2 * flat).sum() / flat.sum().clamp(min=1.0)


def _masked_jerk_loss(
    pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor]
) -> torch.Tensor:
    if pred.size(1) < 4:
        return pred.new_zeros(())
    jerk_pred = pred[:, 3:] - 3 * pred[:, 2:-1] + 3 * pred[:, 1:-2] - pred[:, :-3]
    jerk_target = target[:, 3:] - 3 * target[:, 2:-1] + 3 * target[:, 1:-2] - target[:, :-3]
    if mask is None:
        return F.mse_loss(jerk_pred, jerk_target)
    flat = mask[:, 3:].unsqueeze(-1).float()
    return ((jerk_pred - jerk_target) ** 2 * flat).sum() / flat.sum().clamp(min=1.0)


def bone_length_consistency_loss(pred: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Penalize temporal variation of every bone length in pred."""
    loss = pred.new_zeros(())
    if pred.size(1) < 2:
        return loss
    for name, sl in PART_SLICES.items():
        part = pred[:, :, sl].reshape(pred.size(0), pred.size(1), -1, 3)
        bones = torch.stack(
            [torch.norm(part[:, 1:, a] - part[:, 1:, b], dim=-1) for a, b in BONE_CONNECTIONS[name]],
            dim=-1,
        )
        if mask is not None:
            flat = mask[:, 1:].unsqueeze(-1).float()
            ref = (bones * flat).sum(dim=1, keepdim=True) / flat.sum(dim=1, keepdim=True).clamp(min=1.0)
            loss = loss + ((bones - ref.detach()) ** 2 * flat).sum() / flat.sum().clamp(min=1.0)
        else:
            ref = bones.mean(dim=1, keepdim=True)
            loss = loss + ((bones - ref.detach()) ** 2).mean()
    return loss


class HierarchicalSignTokenizer(nn.Module):
    """Three-part spatio-temporal hierarchical RVQ-VAE tokenizer."""

    def __init__(
        self,
        pose_dim: int = 150,
        code_dim: int = 128,
        hidden: int = 256,
        semantic_codebook_size: int = 2048,
        kinematic_codebook_size: int = 2048,
        articulatory_codebook_size: int = 2048,
        semantic_levels: int = 2,
        kinematic_levels: int = 2,
        articulatory_levels: int = 1,
        ema_decay: float = 0.99,
        commitment_cost: float = 0.25,
    ):
        super().__init__()
        self.pose_dim = pose_dim
        self.code_dim = code_dim
        self.hidden = hidden
        self.semantic_codebook_size = semantic_codebook_size
        self.kinematic_codebook_size = kinematic_codebook_size
        self.articulatory_codebook_size = articulatory_codebook_size
        self.semantic_levels = semantic_levels
        self.kinematic_levels = kinematic_levels
        self.articulatory_levels = articulatory_levels
        self.ema_decay = ema_decay
        self.commitment_cost = commitment_cost
        self.part_slices = PART_SLICES
        self.parts = nn.ModuleDict(
            {
                name: HierarchicalPartModel(
                    part_dim=sl.stop - sl.start,
                    code_dim=code_dim,
                    hidden=hidden,
                    semantic_codebook_size=semantic_codebook_size,
                    kinematic_codebook_size=kinematic_codebook_size,
                    articulatory_codebook_size=articulatory_codebook_size,
                    semantic_levels=semantic_levels,
                    kinematic_levels=kinematic_levels,
                    articulatory_levels=articulatory_levels,
                    ema_decay=ema_decay,
                    commitment_cost=commitment_cost,
                )
                for name, sl in PART_SLICES.items()
            }
        )

    def set_train_stage(self, stage: str) -> None:
        """Freeze every RVQ stage except the one being trained."""
        if stage == "all":
            for p in self.parameters():
                p.requires_grad_(True)
            self._active_stages = None
            return
        stage_to_active = {
            "semantic": ("semantic",),
            "kinematic": ("semantic", "kinematic"),
            "articulatory": ("semantic", "kinematic", "articulatory"),
        }
        self._active_stages = stage_to_active[stage]
        for part in self.parts.values():
            for name, module in part.stages.items():
                for p in module.parameters():
                    p.requires_grad_(name == stage)

    def _pose_parts(self, pose: torch.Tensor) -> Dict[str, torch.Tensor]:
        if pose.size(-1) == self.pose_dim + 1:
            pose = pose[:, :, : self.pose_dim]
        return {name: pose[:, :, sl] for name, sl in self.part_slices.items()}

    def forward(
        self,
        pose: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        velocity_weight: float = 0.1,
        jerk_weight: float = 0.05,
        bone_weight: float = 0.1,
        active_stages=None,
    ):
        if active_stages is None:
            active_stages = getattr(self, "_active_stages", None)
        rec_parts = {}
        ids = {}
        loss = pose.new_zeros(())
        vq_loss = pose.new_zeros(())
        for name, part_model in self.parts.items():
            x = self._pose_parts(pose)[name]
            rec, part_ids, part_vq = part_model(x, active_stages=active_stages)
            rec_parts[name] = rec
            ids[name] = part_ids
            vq_loss = vq_loss + part_vq
            loss = loss + _masked_mse(rec, x, mask)
        rec = torch.cat([rec_parts["body"], rec_parts["lh"], rec_parts["rh"]], dim=-1)
        loss = (
            loss
            + velocity_weight * _masked_velocity_loss(rec, pose[:, :, : self.pose_dim], mask)
            + jerk_weight * _masked_jerk_loss(rec, pose[:, :, : self.pose_dim], mask)
            + bone_weight * bone_length_consistency_loss(rec, mask)
            + vq_loss
        )
        return rec, ids, loss

    def encode(self, pose: torch.Tensor) -> Dict[str, Dict[str, torch.Tensor]]:
        """Encode into per-part per-level ids."""
        out = {}
        parts = self._pose_parts(pose)
        for name, part_model in self.parts.items():
            out[name] = part_model.encode(parts[name])
        return out

    def decode(
        self, ids: Dict[str, Dict[str, torch.Tensor]], num_frames: int
    ) -> torch.Tensor:
        decoded = []
        for name in ["body", "lh", "rh"]:
            decoded.append(self.parts[name].decode(ids[name], num_frames))
        return torch.cat(decoded, dim=-1)

    def save(self, path: str | Path, extra: Optional[dict] = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "hierarchical_tokenizer_state": self.state_dict(),
            "config": {
                "pose_dim": self.pose_dim,
                "code_dim": self.code_dim,
                "hidden": self.hidden,
                "semantic_codebook_size": self.semantic_codebook_size,
                "kinematic_codebook_size": self.kinematic_codebook_size,
                "articulatory_codebook_size": self.articulatory_codebook_size,
                "semantic_levels": self.semantic_levels,
                "kinematic_levels": self.kinematic_levels,
                "articulatory_levels": self.articulatory_levels,
                "ema_decay": self.ema_decay,
                "commitment_cost": self.commitment_cost,
            },
        }
        if extra:
            state.update(extra)
        torch.save(state, path)

    @classmethod
    def from_checkpoint(
        cls, path: str | Path, device: Optional[str] = None
    ) -> "HierarchicalSignTokenizer":
        path = Path(path)
        ckpt = torch.load(path, map_location=device or "cpu", weights_only=False)
        cfg = ckpt["config"]
        model = cls(
            pose_dim=cfg.get("pose_dim", 150),
            code_dim=cfg.get("code_dim", 128),
            hidden=cfg.get("hidden", 256),
            semantic_codebook_size=cfg.get("semantic_codebook_size", 2048),
            kinematic_codebook_size=cfg.get("kinematic_codebook_size", 2048),
            articulatory_codebook_size=cfg.get("articulatory_codebook_size", 2048),
            semantic_levels=cfg.get("semantic_levels", 2),
            kinematic_levels=cfg.get("kinematic_levels", 2),
            articulatory_levels=cfg.get("articulatory_levels", 1),
            ema_decay=cfg.get("ema_decay", 0.99),
            commitment_cost=cfg.get("commitment_cost", 0.25),
        )
        model.load_state_dict(ckpt["hierarchical_tokenizer_state"])
        model.eval()
        return model
