"""Sign language dataset: loads .text + .skels pairs with language labels."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


FRAME_DIM = 151


class SignLanguageDataset(Dataset):
    """Loads (text, pose) pairs from .text + .skels files."""

    def __init__(
        self,
        data_dir: Path,
        split: str = "train",
        max_samples: int = 0,
        language: str = "ASL",
        normalize: bool = True,
        y_mean: Optional[np.ndarray] = None,
        y_std: Optional[np.ndarray] = None,
        min_motion: float = 0.0,
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.language = language
        self.normalize = normalize
        self.min_motion = min_motion

        text_path = self.data_dir / f"{split}.text"
        skels_path = self.data_dir / f"{split}.skels"
        if not text_path.exists() or not skels_path.exists():
            raise FileNotFoundError(f"Missing {split}.text or {split}.skels in {data_dir}")

        self.texts: List[str] = []
        self.poses: List[np.ndarray] = []

        with text_path.open("r", encoding="utf-8", errors="replace") as t_f, \
             skels_path.open("r", encoding="utf-8", errors="replace") as s_f:
            for text_line, skel_line in zip(t_f, s_f):
                text = text_line.strip()
                if not text:
                    continue
                values = np.fromstring(skel_line, sep=" ", dtype=np.float32)
                usable = (values.size // FRAME_DIM) * FRAME_DIM
                if usable < FRAME_DIM * 2:
                    continue
                pose = values[:usable].reshape(-1, FRAME_DIM)
                if self.min_motion > 0:
                    # frame-to-frame mean abs diff over pose dims (exclude counter)
                    motion = np.abs(np.diff(pose[:, :150], axis=0)).mean()
                    if motion < self.min_motion:
                        continue
                self.texts.append(text)
                self.poses.append(pose)
                if max_samples and len(self.texts) >= max_samples:
                    break

        if not self.texts:
            raise ValueError(f"No usable samples in {data_dir} split={split}")

        self.y_mean = y_mean
        self.y_std = y_std
        if y_mean is None or y_std is None:
            all_poses = np.concatenate(self.poses, axis=0)
            self.y_mean = all_poses.mean(axis=0, keepdims=True).astype(np.float32)
            self.y_std = np.maximum(all_poses.std(axis=0, keepdims=True).astype(np.float32), 1e-6)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> Tuple[str, torch.Tensor, str]:
        """Returns (text_str, pose_tensor, language_tag)."""
        text = self.texts[index]
        pose = self.poses[index].copy()
        if self.normalize and self.y_mean is not None and self.y_std is not None:
            pose = (pose - self.y_mean.squeeze()) / self.y_std.squeeze()
        return text, torch.from_numpy(pose.astype(np.float32)), self.language

    @property
    def frame_dim(self) -> int:
        return FRAME_DIM


def collate_sign_batch(
    batch: Sequence[Tuple[str, torch.Tensor, str]],
) -> Dict[str, torch.Tensor | List[str]]:
    """Collate raw (text, pose, language) tuples into a padded batch."""
    texts: List[str] = []
    poses: List[torch.Tensor] = []
    languages: List[str] = []
    lengths: List[int] = []

    for item in batch:
        texts.append(item[0])
        poses.append(item[1])
        lengths.append(len(item[1]))
        languages.append(item[2])

    max_len = max(lengths)
    batch_size = len(poses)

    pose_padded = torch.zeros(batch_size, max_len, FRAME_DIM)
    pose_mask = torch.zeros(batch_size, max_len, dtype=torch.bool)
    for i, pose in enumerate(poses):
        length = pose.size(0)
        pose_padded[i, :length] = pose
        pose_mask[i, :length] = True

    return {
        "texts": texts,
        "pose": pose_padded,
        "pose_mask": pose_mask,
        "lengths": torch.tensor(lengths, dtype=torch.long),
        "languages": languages,
    }


def build_datasets(
    language_configs: Dict[str, dict],
    split: str = "train",
    max_samples: int = 0,
) -> Dict[str, SignLanguageDataset]:
    """Build datasets for multiple languages from config dict."""
    datasets = {}
    for lang_tag, lang_cfg in language_configs.items():
        data_dir = Path(lang_cfg["data_dir"])
        ds = SignLanguageDataset(
            data_dir=data_dir,
            split=split,
            max_samples=max_samples,
            language=lang_cfg["iso_code"],
            min_motion=lang_cfg.get("min_motion", 0.0),
        )
        datasets[lang_tag] = ds
        mm = lang_cfg.get("min_motion", 0.0)
        suffix = f", frame_dim={ds.frame_dim}" + (f", motion>={mm}" if mm else "")
        print(f"[{lang_cfg['iso_code']}] {split}: {len(ds)} samples{suffix}")
    return datasets
