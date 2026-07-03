"""Dual-language dataset: loads multiple sign language splits for unified training.

Each sample carries a `language` tag which selects per-language projections
in the DualLanguageTransformer during training and inference.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import IterableDataset

from data.slp_dataset import RawTextPoseDataset, collate_batch
from models.text_tokenizer import WordTokenizer


class DualLangDataset(IterableDataset):
    """Iterable dataset that alternates batches from multiple language datasets.

    Each iteration yields a batch from the next language in round-robin order.
    This ensures both languages are seen during training while keeping per-batch
    frame dimensions consistent.
    """

    def __init__(
        self,
        datasets: Dict[str, torch.utils.data.Dataset],
        batch_size: int = 8,
        shuffle: bool = True,
        pad_id: int = 0,
    ):
        self.datasets = datasets
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.pad_id = pad_id
        self.languages = sorted(datasets.keys())

    def _sample_batch(self, lang: str):
        ds = self.datasets[lang]
        indices = list(range(len(ds)))
        if self.shuffle:
            np.random.shuffle(indices)
        batch = [ds[i] for i in indices[:self.batch_size]]
        src, tgt, tgt_len, src_mask, tgt_counter, texts, langs = collate_batch(batch, self.pad_id)
        return src, tgt, tgt_len, src_mask, tgt_counter, lang

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            np.random.seed(worker_info.seed & 0xFFFFFFFF)
        while True:
            for lang in self.languages:
                yield self._sample_batch(lang)

    def __len__(self):
        min_len = min(len(ds) for ds in self.datasets.values())
        return (min_len // self.batch_size) * len(self.languages)


def _auto_frame_dim(skels_path: Path) -> int:
    """Compute GCD of line lengths to determine frame_dim."""
    lengths = []
    with skels_path.open("r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if i >= 20:
                break
            vals = line.split()
            if vals:
                lengths.append(len(vals))

    if not lengths:
        return 151

    g = lengths[0]
    for length in lengths[1:]:
        g = math.gcd(g, length)
    return g if g > 1 else 151


def build_dual_datasets(
    data_dirs: Dict[str, Path],
    tokenizer: WordTokenizer,
    max_samples: int = 0,
):
    """Load multiple language datasets with per-language normalization.

    Returns:
        datasets, y_means, y_stds -- each keyed by language tag.
    """
    y_means: Dict[str, np.ndarray] = {}
    y_stds: Dict[str, np.ndarray] = {}
    datasets: Dict[str, RawTextPoseDataset] = {}

    for lang, data_dir in data_dirs.items():
        skels_path = None
        if (data_dir / "train.skels").exists():
            skels_path = data_dir / "train.skels"
        else:
            for candidate in data_dir.glob("*.skels"):
                skels_path = candidate
                break

        frame_dim = _auto_frame_dim(skels_path) if skels_path else 151
        print(f"[{lang}] auto-detected frame_dim={frame_dim}")

        # Determine which file prefix to use
        if (data_dir / "train.text").exists():
            prefix = "train"
        else:
            text_files = sorted(data_dir.glob("*.text"))
            if not text_files:
                raise FileNotFoundError(f"No .text file found in {data_dir}")
            prefix = text_files[0].stem

        train_ds = RawTextPoseDataset(
            data_dir,
            prefix,
            tokenizer,
            frame_dim=frame_dim,
            max_samples=max_samples,
            language=lang,
        )

        all_poses = np.concatenate(train_ds.poses, axis=0)
        y_mean = all_poses.mean(axis=0, keepdims=True).astype(np.float32)
        y_std = np.maximum(all_poses.std(axis=0, keepdims=True).astype(np.float32), 1e-6)

        train_ds.y_mean = y_mean
        train_ds.y_std = y_std
        y_means[lang] = y_mean
        y_stds[lang] = y_std
        datasets[lang] = train_ds

        print(f"[{lang}] loaded {len(train_ds)} samples, frame_dim={frame_dim}")

    return datasets, y_means, y_stds
