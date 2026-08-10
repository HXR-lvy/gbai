"""MANO-style physics refiner for the 151D sign skeleton.

The 150 coordinate dims are body(8x3) + left hand(21x3) + right hand(21x3).
This module applies a lightweight MANO-like inverse-kinematics pass: the hand
joint tree is re-projected so every bone keeps its reference length and
joints stay inside a human hand's reach. It can be swapped for a full
MANO/SMPL-x forward-kinematics head when the official MANO assets are
available, without changing the pipeline interface.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from src.models.hierarchical_tokenizer import BONE_CONNECTIONS, PART_SLICES


# Tree parent of every 21-point hand joint (0 = wrist root).
HAND_PARENTS = [
    -1, 0, 1, 2, 3,   # thumb
    0, 5, 6, 7,       # index
    0, 9, 10, 11,     # middle
    0, 13, 14, 15,    # ring
    0, 17, 18, 19,    # pinky
]


class MANOIKRefiner(nn.Module):
    """Non-learned anatomical refiner with a light learned fine-tune head."""

    def __init__(
        self,
        iterations: int = 5,
        bone_tolerance: float = 0.02,
        joint_angle_clamp: float = -0.2,
        fine_tune: bool = False,
    ):
        super().__init__()
        self.iterations = int(iterations)
        self.bone_tolerance = float(bone_tolerance)
        self.joint_angle_clamp = float(joint_angle_clamp)
        self.fine_tune = fine_tune
        if fine_tune:
            self.refine_mlp = nn.Sequential(
                nn.Linear(21 * 3, 128),
                nn.SiLU(),
                nn.Linear(128, 21 * 3),
            )
        else:
            self.refine_mlp = None

    def _reference_lengths(self, hand: torch.Tensor) -> torch.Tensor:
        """hand: (..., 21, 3) -> median bone lengths over the time axis."""
        parent = HAND_PARENTS
        bones = []
        for child in range(1, 21):
            p = parent[child]
            bones.append(
                torch.norm(hand[..., child, :] - hand[..., p, :], dim=-1)
            )
        bone_t = torch.stack(bones, dim=-1)  # (..., 20)
        if bone_t.ndim > 2:
            return torch.median(bone_t.reshape(-1, bone_t.shape[-1]), dim=0).values
        return bone_t

    def _project_bones(self, hand: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        out = hand.clone()
        for _ in range(self.iterations):
            for child in range(1, 21):
                p = HAND_PARENTS[child]
                direction = out[..., child, :] - out[..., p, :]
                norm = torch.norm(direction, dim=-1, keepdim=True).clamp(min=1e-6)
                out[..., child, :] = out[..., p, :] + ref[..., child - 1, None] * direction / norm
        return out

    def _clamp_joint_angles(self, hand: torch.Tensor) -> torch.Tensor:
        """Prevent finger hyperextension with a per-triplet cosine floor."""
        out = hand.clone()
        # thumb chain: 0-1-2-3-4
        for chain in ([1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12],
                      [13, 14, 15, 16], [17, 18, 19, 20]):
            for a, b, c in zip(chain[:-1], chain[1:], chain[2:]):
                u1 = out[..., b, :] - out[..., a, :]
                u2 = out[..., c, :] - out[..., b, :]
                n1 = torch.norm(u1, dim=-1, keepdim=True).clamp(min=1e-6)
                n2 = torch.norm(u2, dim=-1, keepdim=True).clamp(min=1e-6)
                cos = (u1 * u2).sum(dim=-1, keepdim=True) / (n1 * n2).clamp(min=1e-6)
                need = cos < self.joint_angle_clamp
                if not need.any():
                    continue
                scale = (self.joint_angle_clamp - cos).clamp(min=0.0)
                mirror = out[..., b, :] - u2 * (1.0 + scale)
                out[..., c, :] = torch.where(need, mirror, out[..., c, :])
        return out

    def refine_sequence(self, pose: torch.Tensor) -> torch.Tensor:
        """pose: (B, T, 150) or (T, 150) -> same shape with legal hands."""
        squeezed = False
        if pose.ndim == 2:
            pose = pose.unsqueeze(0)
            squeezed = True
        out = pose.clone()
        for name in ("lh", "rh"):
            sl = PART_SLICES[name]
            hand = out[..., sl].reshape(out.shape[0], out.shape[1], 21, 3)
            ref = self._reference_lengths(hand).detach()
            hand = self._project_bones(hand, ref)
            hand = self._clamp_joint_angles(hand)
            out[..., sl] = hand.reshape(out.shape[0], out.shape[1], -1)
        if squeezed:
            out = out.squeeze(0)
        return out

    def forward(self, pose: torch.Tensor) -> torch.Tensor:
        if self.refine_mlp is not None:
            shape = pose.shape
            flat = pose.reshape(-1, 150)
            offset = self.refine_mlp(flat[:, 24:150]) * 0.1
            flat = flat.clone()
            flat[:, 24:150] = flat[:, 24:150] + offset
            pose = flat.reshape(shape)
        return self.refine_sequence(pose)

    def save(self, path: str | Path, extra: Optional[dict] = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "mano_refiner_state": self.state_dict(),
            "config": {
                "iterations": self.iterations,
                "bone_tolerance": self.bone_tolerance,
                "joint_angle_clamp": self.joint_angle_clamp,
                "fine_tune": self.fine_tune,
            },
        }
        if extra:
            state.update(extra)
        torch.save(state, path)

    @classmethod
    def from_checkpoint(
        cls, path: str | Path, device: Optional[str] = None
    ) -> "MANOIKRefiner":
        path = Path(path)
        ckpt = torch.load(path, map_location=device or "cpu", weights_only=False)
        cfg = ckpt["config"]
        model = cls(
            iterations=cfg.get("iterations", 5),
            bone_tolerance=cfg.get("bone_tolerance", 0.02),
            joint_angle_clamp=cfg.get("joint_angle_clamp", -0.2),
            fine_tune=cfg.get("fine_tune", False),
        )
        if "mano_refiner_state" in ckpt and len(ckpt["mano_refiner_state"]):
            model.load_state_dict(ckpt["mano_refiner_state"])
        model.eval()
        return model
