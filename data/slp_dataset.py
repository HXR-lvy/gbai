"""Dataset loaders for Progressive Transformer / SignLLM training."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from models.text_tokenizer import WordTokenizer


def build_tgt_counters(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    batch_size = lengths.size(0)
    counters = torch.zeros(batch_size, max_len, 1)
    for index in range(batch_size):
        length = int(lengths[index].item())
        if length <= 1:
            continue
        counters[index, :length, 0] = torch.arange(length) / (length - 1)
    return counters


def collate_batch(
    batch: Sequence[Tuple[torch.Tensor, torch.Tensor, int, str]],
    pad_id: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
    if len(batch[0]) == 5:
        src_list, pose_list, lengths, texts, languages = zip(*batch)
    else:
        src_list, pose_list, lengths, texts = zip(*batch)
        languages = tuple([None] * len(batch))
    src_lengths = torch.tensor([item.size(0) for item in src_list], dtype=torch.long)
    tgt_lengths = torch.tensor(lengths, dtype=torch.long)
    max_src = int(src_lengths.max().item())
    max_tgt = int(tgt_lengths.max().item())
    frame_dim = pose_list[0].size(-1)

    src = torch.full((len(batch), max_src), pad_id, dtype=torch.long)
    for index, tokens in enumerate(src_list):
        src[index, :tokens.size(0)] = tokens

    tgt_poses = torch.zeros(len(batch), max_tgt, frame_dim)
    for index, pose in enumerate(pose_list):
        tgt_poses[index, :pose.size(0)] = pose

    src_padding_mask = src.eq(pad_id)
    tgt_counters = build_tgt_counters(tgt_lengths, max_tgt)
    return src, tgt_poses, tgt_lengths, src_padding_mask, tgt_counters, list(texts), list(languages)


class NpzTextPoseDataset(Dataset):
    """Load fixed-length samples produced by prepare_data.py."""

    def __init__(
        self,
        texts: np.ndarray,
        poses: np.ndarray,
        y_mean: np.ndarray,
        y_std: np.ndarray,
        tokenizer: WordTokenizer,
        normalize: bool = True,
    ):
        self.texts = texts.astype(str).tolist()
        self.poses = poses.astype(np.float32)
        self.y_mean = y_mean.astype(np.float32)
        self.y_std = np.maximum(y_std.astype(np.float32), 1e-6)
        self.tokenizer = tokenizer
        self.normalize = normalize

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, int, str]:
        text = self.texts[index]
        pose = self.poses[index].copy()
        if self.normalize:
            pose = (pose - self.y_mean.squeeze()) / self.y_std.squeeze()
        src = torch.tensor(self.tokenizer.encode(text), dtype=torch.long)
        pose_tensor = torch.from_numpy(pose)
        return src, pose_tensor, pose_tensor.size(0), text


class RawTextPoseDataset(Dataset):
    """
    Load variable-length (text, pose) pairs from phoenix-style .text + .skels files.

    More faithful to Progressive Transformers than fixed-frame npz resampling.
    """

    def __init__(
        self,
        data_dir: Path,
        split: str,
        tokenizer: WordTokenizer,
        frame_dim: int,
        max_samples: int = 0,
        y_mean: Optional[np.ndarray] = None,
        y_std: Optional[np.ndarray] = None,
        language: Optional[str] = None,
    ):
        text_path = data_dir / f"{split}.text"
        skels_path = data_dir / f"{split}.skels"
        if not text_path.exists() or not skels_path.exists():
            raise FileNotFoundError(f"Missing {split}.text or {split}.skels in {data_dir}")

        self.tokenizer = tokenizer
        self.frame_dim = frame_dim
        self.y_mean = y_mean
        self.y_std = y_std
        self.language = language
        self.texts: List[str] = []
        self.poses: List[np.ndarray] = []

        with text_path.open("r", encoding="utf-8", errors="replace") as text_handle, skels_path.open(
            "r", encoding="utf-8", errors="replace"
        ) as skel_handle:
            for text_line, skel_line in zip(text_handle, skel_handle):
                if max_samples and len(self.texts) >= max_samples:
                    break
                text = text_line.strip()
                if not text:
                    continue
                values = np.fromstring(skel_line, sep=" ", dtype=np.float32)
                usable = (values.size // frame_dim) * frame_dim
                if usable == 0:
                    continue
                pose = values[:usable].reshape(-1, frame_dim)
                self.texts.append(text)
                self.poses.append(pose)

        if not self.texts:
            raise ValueError(f"No usable samples in {data_dir} split={split}")

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, int, str]:
        pose = self.poses[index].copy()
        if self.y_mean is not None and self.y_std is not None:
            pose = (pose - self.y_mean.squeeze()) / self.y_std.squeeze()
        src = torch.tensor(self.tokenizer.encode(self.texts[index]), dtype=torch.long)
        pose_tensor = torch.from_numpy(pose.astype(np.float32))
        return src, pose_tensor, pose_tensor.size(0), self.texts[index], self.language


def load_npz_datasets(
    npz_path: Path,
    tokenizer: WordTokenizer,
    normalize: bool = True,
) -> Tuple[NpzTextPoseDataset, NpzTextPoseDataset, dict]:
    data = np.load(npz_path, allow_pickle=True)
    train_ds = NpzTextPoseDataset(
        data["train_texts"],
        data["train_poses"],
        data["y_mean"],
        data["y_std"],
        tokenizer,
        normalize=normalize,
    )
    dev_ds = NpzTextPoseDataset(
        data["dev_texts"],
        data["dev_poses"],
        data["y_mean"],
        data["y_std"],
        tokenizer,
        normalize=normalize,
    )
    meta = {
        "y_mean": data["y_mean"].astype(np.float32),
        "y_std": data["y_std"].astype(np.float32),
        "frames": int(data["frames"]),
        "frame_dim": int(data["frame_dim"]),
    }
    return train_ds, dev_ds, meta

