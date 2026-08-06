"""Streaming-friendly loaders and normalization for .text/.skels data."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from src.models.sign_tokenizer import PART_SLICES


FRAME_DIM = 151
POSE_DIM = 150


def _read_pose_line(line: str) -> Optional[np.ndarray]:
    values = np.fromstring(line, sep=" ", dtype=np.float32)
    usable = (values.size // FRAME_DIM) * FRAME_DIM
    if usable < FRAME_DIM * 8:
        return None
    return values[:usable].reshape(-1, FRAME_DIM)


def load_sign_sequences(
    language_configs: Dict[str, dict],
    split: str = "train",
    max_samples: int = 0,
    min_motion: Optional[Dict[str, float]] = None,
) -> Dict[str, List[Tuple[str, np.ndarray]]]:
    """Load (text, pose) pairs per language. Pose is raw 151-dim."""
    min_motion = min_motion or {}
    out: Dict[str, List[Tuple[str, np.ndarray]]] = {}
    for lang, cfg in language_configs.items():
        data_dir = Path(cfg["data_dir"])
        text_path = data_dir / f"{split}.text"
        skels_path = data_dir / f"{split}.skels"
        if not text_path.exists() or not skels_path.exists():
            raise FileNotFoundError(f"Missing {split}.text or {split}.skels in {data_dir}")
        threshold = min_motion.get(lang, cfg.get("min_motion", 0.0))
        records: List[Tuple[str, np.ndarray]] = []
        with text_path.open("r", encoding="utf-8", errors="replace") as tf, \
             skels_path.open("r", encoding="utf-8", errors="replace") as sf:
            for text_line, skel_line in zip(tf, sf):
                text = text_line.strip()
                if not text:
                    continue
                pose = _read_pose_line(skel_line)
                if pose is None:
                    continue
                if threshold > 0:
                    motion = np.abs(np.diff(pose[:, :POSE_DIM], axis=0)).mean()
                    if motion < threshold:
                        continue
                records.append((text, pose))
                if max_samples and len(records) >= max_samples:
                    break
        if not records:
            raise ValueError(f"No usable {split} samples for {lang} in {data_dir}")
        out[lang] = records
        print(f"[{lang}] {split}: {len(records)} samples")
    return out


def compute_part_stats(
    sequences: Dict[str, List[Tuple[str, np.ndarray]]]
) -> Dict[str, Dict[str, Dict[str, np.ndarray]]]:
    """Per-language, per-part mean/std computed over all frames."""
    stats: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}
    for lang, records in sequences.items():
        stats[lang] = {}
        all_parts = {name: [] for name in PART_SLICES}
        for _, pose in records:
            for name, sl in PART_SLICES.items():
                all_parts[name].append(pose[:, sl])
        for name, arrays in all_parts.items():
            data = np.concatenate(arrays, axis=0).astype(np.float64)
            stats[lang][name] = {
                "mean": data.mean(axis=0),
                "std": np.maximum(data.std(axis=0), 1e-6),
            }
    return stats


def normalize_pose(
    pose: np.ndarray,
    stats: Dict[str, Dict[str, Dict[str, np.ndarray]]],
    language: str,
) -> np.ndarray:
    """Normalize each part with per-language stats; output 150 dims."""
    out = np.zeros((pose.shape[0], POSE_DIM), dtype=np.float32)
    for name, sl in PART_SLICES.items():
        s = stats[language][name]
        out[:, sl] = (pose[:, sl] - s["mean"]) / s["std"]
    return out


def denormalize_pose(
    pose: np.ndarray,
    stats: Dict[str, Dict[str, Dict[str, np.ndarray]]],
    language: str,
) -> np.ndarray:
    """Denormalize 150 dims and append a linear counter -> 151 dims."""
    out = np.zeros((pose.shape[0], FRAME_DIM), dtype=np.float32)
    for name, sl in PART_SLICES.items():
        s = stats[language][name]
        out[:, sl] = pose[:, sl] * s["std"] + s["mean"]
    frames = pose.shape[0]
    if frames > 1:
        out[:, 150] = np.linspace(0.0, 1.0, frames)
    return out


def fit_mean_codebooks(
    sequences: Dict[str, List[Tuple[str, np.ndarray]]],
    stats: Dict[str, Dict[str, Dict[str, np.ndarray]]],
    n_clusters: int = 512,
    iters: int = 15,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """K-means centroids of per-sequence mean poses (normalized space).

    Returns {part: (n_clusters, part_dim) float32} used as the per-part
    mean codebook: the first token of each part encodes the sequence's
    average pose, and the temporal VQ-VAE codes the residual.
    """
    rng = np.random.default_rng(seed)
    all_means: Dict[str, List[np.ndarray]] = {name: [] for name in PART_SLICES}
    for lang, records in sequences.items():
        for _, pose in records:
            norm = normalize_pose(pose, stats, lang)
            for name, sl in PART_SLICES.items():
                all_means[name].append(norm[:, sl].mean(axis=0))

    out: Dict[str, np.ndarray] = {}
    for name, arrays in all_means.items():
        data = np.stack(arrays).astype(np.float32)
        m, dim = data.shape
        k = min(n_clusters, m)
        pick = rng.choice(m, size=k, replace=False)
        centroids = data[pick].copy()
        for _ in range(iters):
            dists = ((data[:, None, :] - centroids[None, :, :]) ** 2).sum(-1)
            assign = dists.argmin(axis=1)
            new_c = np.zeros_like(centroids)
            count = np.zeros(k, dtype=np.int64)
            for j in range(k):
                sel = assign == j
                if sel.any():
                    new_c[j] = data[sel].mean(axis=0)
                    count[j] = int(sel.sum())
            empty = count == 0
            if empty.any():
                repl = rng.choice(m, size=int(empty.sum()), replace=False)
                new_c[empty] = data[repl]
            centroids = new_c
        out[name] = centroids
    return out

def _kmeans_unit(
    data: torch.Tensor,
    n_clusters: int,
    iters: int = 8,
    seed: int = 42,
) -> torch.Tensor:
    """Unit-sphere k-means on residual latent directions."""
    n_clusters = min(n_clusters, data.size(0))
    g = torch.Generator(device=data.device).manual_seed(seed)
    idx = torch.randperm(data.size(0), generator=g, device=data.device)[:n_clusters]
    centroids = F.normalize(data[idx], dim=-1)
    for _ in range(iters):
        assign = torch.empty(data.size(0), dtype=torch.long, device=data.device)
        chunk = 32768
        for start in range(0, data.size(0), chunk):
            end = min(start + chunk, data.size(0))
            assign[start:end] = (data[start:end] @ centroids.t()).argmax(dim=1)
        new_c = torch.zeros_like(centroids)
        count = torch.zeros(n_clusters, device=data.device)
        new_c.scatter_add_(0, assign.unsqueeze(1).expand(-1, data.size(1)), data)
        count.scatter_add_(0, assign, torch.ones(data.size(0), device=data.device))
        empty = count < 1
        if empty.any():
            n_empty = int(empty.sum().item())
            repl = torch.randint(0, data.size(0), (n_empty,), device=data.device)
            new_c[empty] = data[repl]
            count[empty] = 1.0
        centroids = F.normalize(new_c / count.unsqueeze(1).clamp(min=1.0), dim=-1)
    return centroids


def fit_residual_codebooks(
    model,
    dataset,
    device,
    n_clusters: int,
    max_tokens: int = 200000,
    iters: int = 8,
    seed: int = 42,
):
    """Collect continuous residual latents and fit post-hoc k-means codes."""
    model.eval()
    collected = {name: [] for name in model.parts}
    with torch.no_grad():
        for rec in dataset.records:
            pose = torch.from_numpy(rec["pose"]).unsqueeze(0).to(device)
            if pose.size(1) < 8:
                continue
            mask = torch.ones(pose.size(1), dtype=torch.bool, device=device).unsqueeze(0)
            parts = model._pose_parts(pose)
            for name, part in model.parts.items():
                x = parts[name]
                mean = model._masked_mean(x, mask)
                centroids = model.mean_centroids[name].to(x.device)
                dist = ((mean.unsqueeze(1) - centroids.unsqueeze(0)) ** 2).sum(-1)
                mean_hat = centroids[dist.argmin(dim=1)]
                residual = x - mean_hat.unsqueeze(1)
                z_n = part.continuous_latent(residual)
                collected[name].append(
                    z_n.permute(0, 2, 1).reshape(-1, z_n.size(1)).cpu()
                )
    out = {}
    for name in model.parts:
        data = torch.cat(collected[name], dim=0)
        if data.size(0) > max_tokens:
            pick = torch.randperm(data.size(0), generator=torch.Generator().manual_seed(seed))[:max_tokens]
            data = data[pick]
        print(f"Fitting residual codebook {name}: {data.size(0)} tokens")
        out[name] = _kmeans_unit(data.to(device), n_clusters, iters=iters, seed=seed).cpu()
    return out



class SignTokenDataset(Dataset):
    """Normalized pose sequences for VQ-VAE training."""

    def __init__(
        self,
        sequences: Dict[str, List[Tuple[str, np.ndarray]]],
        stats: Dict[str, Dict[str, Dict[str, np.ndarray]]],
        split: str = "train",
    ):
        self.records: List[dict] = []
        for lang, records in sequences.items():
            for text, pose in records:
                self.records.append(
                    {
                        "text": text,
                        "language": lang,
                        "pose": normalize_pose(pose, stats, lang),
                        "frames": pose.shape[0],
                    }
                )
        self.split = split

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        return self.records[index]


class SignWindowCollator:
    """Crop/pad a batch to a fixed window for VQ-VAE training."""

    def __init__(self, window: int = 128, random_crop: bool = True):
        self.window = window
        self.random_crop = random_crop

    def __call__(self, batch: Sequence[dict]) -> Dict[str, torch.Tensor]:
        texts = [r["text"] for r in batch]
        languages = [r["language"] for r in batch]
        poses = []
        masks = []
        for r in batch:
            pose = torch.from_numpy(r["pose"])
            t = pose.size(0)
            if t >= self.window:
                start = (
                    int(np.random.randint(0, t - self.window + 1))
                    if self.random_crop
                    else 0
                )
                crop = pose[start : start + self.window]
                mask = torch.ones(self.window, dtype=torch.bool)
            else:
                crop = torch.zeros(self.window, pose.size(1), dtype=torch.float32)
                crop[:t] = pose
                mask = torch.zeros(self.window, dtype=torch.bool)
                mask[:t] = True
            poses.append(crop)
            masks.append(mask)
        return {
            "texts": texts,
            "languages": languages,
            "pose": torch.stack(poses),
            "pose_mask": torch.stack(masks),
        }


def split_records(
    sequences: Dict[str, List[Tuple[str, np.ndarray]]], val_ratio: float = 0.1, seed: int = 42
):
    """Split combined language records into train/val dicts."""
    rng = np.random.default_rng(seed)
    train: Dict[str, List[Tuple[str, np.ndarray]]] = {}
    val: Dict[str, List[Tuple[str, np.ndarray]]] = {}
    for lang, records in sequences.items():
        idx = rng.permutation(len(records))
        n_val = max(1, int(round(len(records) * val_ratio))) if len(records) > 1 else 0
        val[lang] = [records[i] for i in idx[:n_val]]
        train[lang] = [records[i] for i in idx[n_val:]]
    return train, val
