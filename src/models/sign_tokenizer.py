"""VQ-VAE based discrete sign tokenizer for Qwen text-to-sign training.

The 151-dim skeleton frame is split into three parts:
    body (8x3=24), left hand (21x3=63), right hand (21x3=63).
Each part gets its own 1D-CNN VQ-VAE with temporal downsampling so the
resulting token sequence is short enough for an autoregressive LLM.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


PART_SLICES = {
    "body": slice(0, 24),
    "lh": slice(24, 87),
    "rh": slice(87, 150),
}


class VectorQuantizer(nn.Module):
    def __init__(self, n_e: int, e_dim: int):
        super().__init__()
        self.n_e = n_e
        self.e_dim = e_dim
        self.embedding = nn.Embedding(n_e, e_dim)
        self.embedding.weight.data.uniform_(-1.0 / n_e, 1.0 / n_e)

    def forward(self, z: torch.Tensor):
        """z: (B, C, N) -> quantized (B, C, N), ids (B, N), commitment loss."""
        b, c, n = z.shape
        zf = z.permute(0, 2, 1).reshape(-1, c)
        dist = (
            zf.pow(2).sum(1, keepdim=True)
            + self.embedding.weight.pow(2).sum(1)
            - 2 * zf @ self.embedding.weight.t()
        )
        idx = dist.argmin(dim=1)
        z_q = self.embedding(idx).reshape(b, n, c).permute(0, 2, 1)
        commit = F.mse_loss(z_q.detach(), z) + 0.25 * F.mse_loss(z_q, z.detach())
        z_q = z + (z_q - z).detach()
        return z_q, idx.view(b, n), commit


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


class PartVQVAE(nn.Module):
    """Single-part 1D-CNN VQ-VAE with temporal downsampling."""

    def __init__(
        self,
        part_dim: int,
        codebook_size: int = 512,
        code_dim: int = 256,
        hidden: int = 256,
        downsample: int = 8,
    ):
        super().__init__()
        self.part_dim = part_dim
        self.codebook_size = codebook_size
        self.code_dim = code_dim
        self.hidden = hidden
        self.downsample = downsample

        layers = []
        in_ch = part_dim
        for _ in range(3):
            layers.append(nn.Conv1d(in_ch, hidden, kernel_size=4, stride=2, padding=1))
            layers.append(nn.SiLU())
            layers.append(ConvResBlock(hidden))
            in_ch = hidden
        self.encoder = nn.Sequential(*layers)
        self.proj = nn.Conv1d(hidden, code_dim, 1)
        self.quantizer = VectorQuantizer(codebook_size, code_dim)

        self.dec_proj = nn.Conv1d(code_dim, hidden, 1)
        up = []
        for _ in range(3):
            up.append(
                nn.ConvTranspose1d(
                    hidden, hidden, kernel_size=4, stride=2, padding=1, output_padding=1
                )
            )
            up.append(nn.SiLU())
            up.append(ConvResBlock(hidden))
        self.decoder = nn.Sequential(*up)
        self.out = nn.Conv1d(hidden, part_dim, 1)

    def _encode_len(self, length: int) -> int:
        for _ in range(3):
            length = (length + 2 - 4) // 2 + 1
        return max(length, 1)

    def encode(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None):
        """x: (B, T, part_dim) -> tokens (B, N), commit loss."""
        x = x.transpose(1, 2)
        h = self.encoder(x)
        z = self.proj(h)
        z_q, ids, commit = self.quantizer(z)
        return ids, commit

    def decode_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        """ids: (B, N) -> pose part (B, T, part_dim)."""
        z_q = self.quantizer.embedding(ids).transpose(1, 2)
        h = self.decoder(self.dec_proj(z_q))
        return self.out(h).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        velocity_weight: float = 0.1,
    ):
        """x: (B, T, part_dim), mask: (B, T) True for valid frames."""
        b, t, _ = x.shape
        ids, commit = self.encode(x, mask)
        rec = self.decode_tokens(ids)
        if rec.size(1) > t:
            rec = rec[:, :t, :]
        elif rec.size(1) < t:
            rec = F.pad(rec, (0, 0, 0, t - rec.size(1)))

        flat_mask = mask.unsqueeze(-1).float() if mask is not None else None
        if flat_mask is not None:
            rec_loss = ((rec - x) ** 2 * flat_mask).sum() / flat_mask.sum().clamp(min=1)
        else:
            rec_loss = F.mse_loss(rec, x)

        vel_loss = torch.tensor(0.0, device=x.device)
        if velocity_weight > 0 and t >= 3:
            vel_x = (x[:, 2:] - x[:, 1:-1]) - (x[:, 1:-1] - x[:, :-2])
            vel_rec = (rec[:, 2:] - rec[:, 1:-1]) - (rec[:, 1:-1] - rec[:, :-2])
            if flat_mask is not None:
                m = flat_mask[:, 2:]
                vel_loss = ((vel_rec - vel_x) ** 2 * m).sum() / m.sum().clamp(min=1)
            else:
                vel_loss = F.mse_loss(vel_rec, vel_x)

        return rec, ids, rec_loss + velocity_weight * vel_loss + commit


class SignTokenizer(nn.Module):
    """Three-part VQ-VAE tokenizer over 150-dim pose frames."""

    def __init__(
        self,
        codebook_size: int = 512,
        code_dim: int = 256,
        hidden: int = 256,
        downsample: int = 8,
        pose_dim: int = 150,
    ):
        super().__init__()
        self.codebook_size = codebook_size
        self.code_dim = code_dim
        self.hidden = hidden
        self.downsample = downsample
        self.pose_dim = pose_dim
        self.part_slices = PART_SLICES
        self.parts = nn.ModuleDict(
            {
                "body": PartVQVAE(24, codebook_size, code_dim, hidden, downsample),
                "lh": PartVQVAE(63, codebook_size, code_dim, hidden, downsample),
                "rh": PartVQVAE(63, codebook_size, code_dim, hidden, downsample),
            }
        )

    def _pose_parts(self, pose: torch.Tensor) -> Dict[str, torch.Tensor]:
        if pose.size(-1) == self.pose_dim + 1:
            pose = pose[:, :, : self.pose_dim]
        return {k: pose[:, :, sl] for k, sl in self.part_slices.items()}

    def forward(
        self,
        pose: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        velocity_weight: float = 0.1,
    ):
        rec_parts = {}
        ids = {}
        loss = torch.tensor(0.0, device=pose.device)
        for name, part in self._pose_parts(pose).items():
            rec, part_ids, part_loss = self.parts[name](
                part, mask, velocity_weight=velocity_weight
            )
            rec_parts[name] = rec
            ids[name] = part_ids
            loss = loss + part_loss
        rec = torch.cat(
            [rec_parts["body"], rec_parts["lh"], rec_parts["rh"]], dim=-1
        )
        return rec, ids, loss

    def encode(
        self, pose: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        ids = {}
        for name, part in self._pose_parts(pose).items():
            ids[name], _ = self.parts[name].encode(part, mask)
        return ids

    def decode(
        self, ids: Dict[str, torch.Tensor], num_frames: Optional[int] = None
    ) -> torch.Tensor:
        """Decode part token ids into (B, T, 150) normalized pose."""
        lengths = [v.size(1) for v in ids.values()]
        max_len = max(lengths)
        if num_frames is None:
            num_frames = max_len * self.downsample
        decoded = []
        for name in ["body", "lh", "rh"]:
            part = self.parts[name].decode_tokens(ids[name])
            if part.size(1) > num_frames:
                part = part[:, :num_frames, :]
            elif part.size(1) < num_frames:
                part = F.pad(part, (0, 0, 0, num_frames - part.size(1)))
            decoded.append(part)
        return torch.cat(decoded, dim=-1)

    def save(self, path: str | Path, extra: Optional[dict] = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "sign_tokenizer_state": self.state_dict(),
            "config": {
                "codebook_size": self.codebook_size,
                "code_dim": self.code_dim,
                "hidden": self.hidden,
                "downsample": self.downsample,
                "pose_dim": self.pose_dim,
            },
        }
        if extra:
            state.update(extra)
        torch.save(state, path)

    @classmethod
    def from_checkpoint(
        cls, path: str | Path, device: Optional[str] = None
    ) -> "SignTokenizer":
        path = Path(path)
        ckpt = torch.load(path, map_location=device or "cpu", weights_only=False)
        cfg = ckpt["config"]
        model = cls(
            codebook_size=cfg["codebook_size"],
            code_dim=cfg["code_dim"],
            hidden=cfg.get("hidden", 256),
            downsample=cfg["downsample"],
            pose_dim=cfg.get("pose_dim", 150),
        )
        model.load_state_dict(ckpt["sign_tokenizer_state"])
        model.eval()
        return model
