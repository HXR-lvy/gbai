"""VQ-VAE based discrete sign tokenizer for Qwen text-to-sign training.

The 151-dim skeleton frame is split into three parts:
    body (8x3=24), left hand (21x3=63), right hand (21x3=63).
Each part gets its own 1D-CNN VQ-VAE with temporal downsampling so the
resulting token sequence is short enough for an autoregressive LLM.

Mean-residual design: each part emits one *mean token* (k-means centroid of
the per-sequence average pose) followed by temporal residual tokens. The
decoded pose is `mean_centroid + residual_sequence`. During tokenizer
training the exact window mean is subtracted, so the temporal VQ-VAE only
has to model motion around the average pose.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


PART_SLICES = {
    "body": slice(0, 24),
    "lh": slice(24, 87),
    "rh": slice(87, 150),
}


class VectorQuantizer(nn.Module):
    """Unit-sphere VQ: cosine selection + fixed decoder-code norm.

    Both training and inference feed the decoder `e_norm * code_norm`, so
    encode/decode stay consistent. Selecting by cosine on the unit sphere
    avoids the norm-bias codebook collapse, and the fixed output norm keeps
    the decoder at a healthy input magnitude.
    """

    def __init__(
        self,
        n_e: int,
        e_dim: int,
        code_norm: float = 5.0,
        decay: float = 0.99,
        commitment_cost: float = 0.25,
    ):
        super().__init__()
        self.n_e = n_e
        self.e_dim = e_dim
        self.code_norm = code_norm
        self.decay = decay
        self.commitment_cost = commitment_cost
        self.embedding = nn.Embedding(n_e, e_dim)
        nn.init.normal_(self.embedding.weight, std=1.0)
        self.register_buffer("ema_count", torch.zeros(n_e))
        self.register_buffer("ema_sum", torch.zeros(n_e, e_dim))
        self.register_buffer("_inited", torch.tensor(False))
        self.register_buffer("_step", torch.tensor(0))
        self._buf: Optional[torch.Tensor] = None

    def _maybe_init(self, z_n: torch.Tensor) -> None:
        """Initialize code directions from real encoder outputs."""
        if self._inited:
            return
        if self._buf is None:
            self._buf = z_n.detach()
        else:
            self._buf = torch.cat([self._buf, z_n.detach()], dim=0)
        if self._buf.shape[0] < self.n_e:
            return
        with torch.no_grad():
            pick = torch.randperm(self._buf.shape[0])[: self.n_e]
            self.embedding.weight.data.copy_(self._buf[pick])
            self.ema_sum.copy_(self._buf[pick])
            self.ema_count.fill_(1.0)
            self._inited.fill_(True)
            self._buf = None

    def _normed_codes(self, ids: torch.Tensor) -> torch.Tensor:
        """(..., N) ids -> (..., N, e_dim) normalized code vectors."""
        e = self.embedding(ids)
        return F.normalize(e, dim=-1) * self.code_norm

    def forward(self, z: torch.Tensor):
        """z: (B, C, N) -> quantized (B, C, N), ids (B, N), commit loss."""
        b, c, n = z.shape
        zf = z.permute(0, 2, 1).reshape(-1, c)
        z_n = F.normalize(zf, dim=1)
        if self.training:
            self._maybe_init(z_n)
        if not self._inited:
            # Not enough data yet: behave like the continuous warmup stage.
            z_q = (z_n * self.code_norm).reshape(b, n, c).permute(0, 2, 1)
            idx = torch.zeros(b, n, dtype=torch.long, device=z.device)
            return z_q, idx, z.new_zeros(())
        e_n = F.normalize(self.embedding.weight.detach(), dim=1)
        dist = -(z_n @ e_n.t())
        idx = dist.argmin(dim=1)
        if self.training:
            with torch.no_grad():
                one_hot = torch.zeros(
                    zf.shape[0], self.n_e, dtype=torch.float32, device=z.device
                )
                one_hot.scatter_(1, idx.unsqueeze(1), 1.0)
                self._step.add_(1)
                self.ema_count.mul_(self.decay).add_(
                    one_hot.sum(0), alpha=1.0 - self.decay
                )
                self.ema_sum.mul_(self.decay).add_(
                    one_hot.t() @ z_n, alpha=1.0 - self.decay
                )
                total = self.ema_count.sum()
                count = (self.ema_count + 1e-5) / (total + self.n_e * 1e-5) * total
                self.embedding.weight.data.copy_(
                    F.normalize(
                        self.ema_sum / count.unsqueeze(1).clamp(min=1e-6), dim=1
                    )
                )
                # Very gentle restart of truly-dead codes so a converged
                # codebook is never disturbed en masse.
                if self._step % 500 == 0:
                    dead = self.ema_count < 0.01
                    n_dead = int(dead.sum().item())
                    if n_dead > 0:
                        n_restart = min(n_dead, 32)
                        pick = torch.randperm(z_n.shape[0])[:n_restart]
                        dead_idx = dead.nonzero(as_tuple=True)[0][:n_restart]
                        self.embedding.weight.data[dead_idx] = z_n[pick]
                        self.ema_sum.data[dead_idx] = z_n[pick]
                        self.ema_count.data[dead_idx] = 1.0
        z_q = (e_n[idx] * self.code_norm).reshape(b, n, c).permute(0, 2, 1)
        commit = self.commitment_cost * F.mse_loss(z_n, e_n[idx].detach())
        # Numerically stable straight-through: forward value is the quantized
        # code, gradients flow through z as identity. `z + (z_q - z).detach()`
        # is equivalent but suffers catastrophic cancellation in float32 when
        # ||z|| >> code_norm.
        z_q = z_q.detach() + (z - z.detach())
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
    """Single-part 1D-CNN VQ-VAE modeling the mean-subtracted residual."""

    def __init__(
        self,
        part_dim: int,
        codebook_size: int = 512,
        code_dim: int = 256,
        hidden: int = 256,
        downsample: int = 8,
        ema_decay: float = 0.999,
        commitment_cost: float = 0.05,
    ):
        super().__init__()
        self.part_dim = part_dim
        self.codebook_size = codebook_size
        self.code_dim = code_dim
        self.hidden = hidden
        self.downsample = downsample
        self.ema_decay = ema_decay
        self.commitment_cost = commitment_cost

        layers = []
        in_ch = part_dim
        for _ in range(3):
            layers.append(nn.Conv1d(in_ch, hidden, kernel_size=4, stride=2, padding=1))
            layers.append(nn.SiLU())
            layers.append(ConvResBlock(hidden))
            in_ch = hidden
        self.encoder = nn.Sequential(*layers)
        self.proj = nn.Conv1d(hidden, code_dim, 1)
        self.quantizer = VectorQuantizer(
            codebook_size,
            code_dim,
            decay=ema_decay,
            commitment_cost=commitment_cost,
        )

        self.dec_proj = nn.Conv1d(code_dim, hidden, 1)
        up = []
        for _ in range(3):
            up.append(
                nn.ConvTranspose1d(
                    hidden, hidden, kernel_size=4, stride=2, padding=1, output_padding=0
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

    def _masked_mean(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Masked temporal mean: (B, T, part_dim) -> (B, part_dim)."""
        if mask is None:
            return x.mean(dim=1)
        fm = mask.unsqueeze(-1).float()
        return (x * fm).sum(dim=1) / fm.sum(dim=1).clamp(min=1.0)

    def encode_temporal(self, x: torch.Tensor, quantize: bool = True):
        """x: (B, T, part_dim) -> (z_q, residual ids (B, N), commit loss)."""
        x = x.transpose(1, 2)
        h = self.encoder(x)
        z = self.proj(h)
        if quantize:
            z_q, ids, commit = self.quantizer(z)
        else:
            b, c, n = z.shape
            z_q = F.normalize(z, dim=1, eps=1e-2) * self.quantizer.code_norm
            ids = torch.zeros(b, n, dtype=torch.long, device=z.device)
            commit = z.new_zeros(())
        return z_q, ids, commit

    def continuous_latent(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, part_dim) -> unit-norm latent (B, C, N)."""
        x = x.transpose(1, 2)
        h = self.encoder(x)
        z = self.proj(h)
        return F.normalize(z, dim=1, eps=1e-2)

    def _decode_latent(self, z_q: torch.Tensor) -> torch.Tensor:
        """z_q: (B, C, N) -> residual pose part (B, T, part_dim)."""
        h = self.decoder(self.dec_proj(z_q))
        return self.out(h).transpose(1, 2)

    def decode_temporal(self, ids: torch.Tensor) -> torch.Tensor:
        """ids: (B, N) -> residual pose part (B, T, part_dim)."""
        z_q = self.quantizer._normed_codes(ids).transpose(1, 2)
        return self._decode_latent(z_q)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        velocity_weight: float = 0.1,
        quantize: bool = True,
        mean_hat: Optional[torch.Tensor] = None,
    ):
        """x: (B, T, part_dim), mask: (B, T) True for valid frames."""
        b, t, _ = x.shape
        mean = (
            self._masked_mean(x, mask) if mean_hat is None else mean_hat
        )  # (B, part_dim)
        residual = x - mean.unsqueeze(1)
        z_q, ids, commit = self.encode_temporal(residual, quantize=quantize)
        rec = self._decode_latent(z_q)
        rec = mean.unsqueeze(1) + rec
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
    """Three-part mean-residual VQ-VAE over 150-dim pose frames."""

    def __init__(
        self,
        codebook_size: int = 512,
        code_dim: int = 256,
        hidden: int = 256,
        downsample: int = 8,
        pose_dim: int = 150,
        mean_codebook_size: int = 512,
        ema_decay: float = 0.999,
        commitment_cost: float = 0.05,
    ):
        super().__init__()
        self.codebook_size = codebook_size
        self.code_dim = code_dim
        self.hidden = hidden
        self.downsample = downsample
        self.pose_dim = pose_dim
        self.mean_codebook_size = mean_codebook_size
        self.ema_decay = ema_decay
        self.commitment_cost = commitment_cost
        self.part_slices = PART_SLICES
        self.parts = nn.ModuleDict(
            {
                "body": PartVQVAE(
                    24, codebook_size, code_dim, hidden, downsample,
                    ema_decay=ema_decay, commitment_cost=commitment_cost,
                ),
                "lh": PartVQVAE(
                    63, codebook_size, code_dim, hidden, downsample,
                    ema_decay=ema_decay, commitment_cost=commitment_cost,
                ),
                "rh": PartVQVAE(
                    63, codebook_size, code_dim, hidden, downsample,
                    ema_decay=ema_decay, commitment_cost=commitment_cost,
                ),
            }
        )
        self.mean_centroids: Optional[Dict[str, torch.Tensor]] = None
        self.residual_centroids: Optional[Dict[str, torch.Tensor]] = None

    def _pose_parts(self, pose: torch.Tensor) -> Dict[str, torch.Tensor]:
        if pose.size(-1) == self.pose_dim + 1:
            pose = pose[:, :, : self.pose_dim]
        return {k: pose[:, :, sl] for k, sl in self.part_slices.items()}

    @staticmethod
    def _masked_mean(
        x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if mask is None:
            return x.mean(dim=1)
        fm = mask.unsqueeze(-1).float()
        return (x * fm).sum(dim=1) / fm.sum(dim=1).clamp(min=1.0)

    def _require_centroids(self) -> None:
        if self.mean_centroids is None:
            raise ValueError(
                "mean_centroids missing: this tokenizer checkpoint was not "
                "trained with the mean-residual codebook"
            )

    def forward(
        self,
        pose: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        velocity_weight: float = 0.1,
        quantize: bool = True,
    ):
        rec_parts = {}
        ids = {}
        loss = torch.tensor(0.0, device=pose.device)
        parts = self._pose_parts(pose)
        for name, part in self.parts.items():
            x = parts[name]
            mean_hat = None
            if self.mean_centroids is not None:
                mean = self._masked_mean(x, mask)
                centroids = self.mean_centroids[name].to(x.device)
                dist = ((mean.unsqueeze(1) - centroids.unsqueeze(0)) ** 2).sum(-1)
                mean_ids = dist.argmin(dim=1)
                mean_hat = centroids[mean_ids]
            rec, part_ids, part_loss = self.parts[name](
                x,
                mask,
                velocity_weight=velocity_weight,
                quantize=quantize,
                mean_hat=mean_hat,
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
        """Encode pose into per-part [mean_code, residual codes...] ids."""
        self._require_centroids()
        ids = {}
        parts = self._pose_parts(pose)
        for name, part in self.parts.items():
            x = parts[name]
            mean = self._masked_mean(x, mask)  # (B, part_dim)
            centroids = self.mean_centroids[name].to(x.device)  # (K, part_dim)
            dist = ((mean.unsqueeze(1) - centroids.unsqueeze(0)) ** 2).sum(-1)
            mean_ids = dist.argmin(dim=1, keepdim=True)  # (B, 1)
            mean_hat = centroids[mean_ids.squeeze(1)]  # (B, part_dim)
            residual = x - mean_hat.unsqueeze(1)
            _, resid_ids, _ = part.encode_temporal(residual)
            ids[name] = torch.cat([mean_ids, resid_ids], dim=1)
        return ids

    def decode(
        self, ids: Dict[str, torch.Tensor], num_frames: Optional[int] = None
    ) -> torch.Tensor:
        """Decode per-part [mean_code, residual codes...] into (B, T, 150)."""
        self._require_centroids()
        lengths = [v.size(1) for v in ids.values()]
        max_len = max(lengths) - 1  # first code is the per-part mean
        if num_frames is None:
            num_frames = max_len * self.downsample
        decoded = []
        for name in ["body", "lh", "rh"]:
            part = self.parts[name]
            mean_ids = ids[name][:, :1]
            resid_ids = ids[name][:, 1:]
            centroids = self.mean_centroids[name].to(ids[name].device)
            mean_hat = centroids[mean_ids.squeeze(1)]  # (B, part_dim)
            out = mean_hat.unsqueeze(1) + part.decode_temporal(resid_ids)
            if out.size(1) > num_frames:
                out = out[:, :num_frames, :]
            elif out.size(1) < num_frames:
                out = F.pad(out, (0, 0, 0, num_frames - out.size(1)))
            decoded.append(out)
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
                "mean_codebook_size": self.mean_codebook_size,
            },
        }
        if self.mean_centroids is not None:
            state["mean_centroids"] = {
                k: v.detach().cpu().numpy() for k, v in self.mean_centroids.items()
            }
        if self.residual_centroids is not None:
            state["residual_centroids"] = {
                k: v.detach().cpu().numpy() for k, v in self.residual_centroids.items()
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
            mean_codebook_size=cfg.get("mean_codebook_size", 512),
        )
        model.load_state_dict(ckpt["sign_tokenizer_state"])
        if "mean_centroids" in ckpt:
            model.mean_centroids = {
                k: torch.as_tensor(np.asarray(v, dtype=np.float32))
                for k, v in ckpt["mean_centroids"].items()
            }
        if "residual_centroids" in ckpt:
            model.residual_centroids = {
                k: torch.as_tensor(np.asarray(v, dtype=np.float32))
                for k, v in ckpt["residual_centroids"].items()
            }
        model.eval()
        return model
