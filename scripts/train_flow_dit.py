#!/usr/bin/env python3
"""Train the Flow-DiT conditional flow matching generator (Stage 2).

Usage:
    python scripts/train_flow_dit.py --config configs/qwen_slp_v2.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.sign_data import (
    compute_part_stats,
    load_sign_sequences,
    normalize_pose,
    split_records,
)
from src.models.flow_dit import FlowDiT, flow_matching_loss
from src.models.hierarchical_tokenizer import HierarchicalSignTokenizer
from src.utils.helpers import load_config, set_seed


class FlowDiTDataset(Dataset):
    """Normalized pose windows; planner conditions are encoded on the fly."""

    def __init__(self, records, stats, window: int, train: bool = True):
        self.items = []
        for lang, seqs in records.items():
            for text, raw_pose in seqs:
                norm = normalize_pose(raw_pose, stats, lang)
                if norm.shape[0] < window:
                    continue
                self.items.append(
                    {
                        "pose": norm.astype(np.float32),
                        "language": lang,
                    }
                )
        self.window = window
        self.train = train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        pose = torch.from_numpy(item["pose"])
        t = pose.size(0)
        if self.train:
            start = int(np.random.randint(0, t - self.window + 1))
        else:
            start = 0
        return {
            "pose": pose[start : start + self.window],
            "language": item["language"],
        }


def _collate(batch):
    return {
        "pose": torch.stack([b["pose"] for b in batch]),
        "languages": [b["language"] for b in batch],
    }


def _serialize_stats(stats):
    out = {}
    for lang, parts in stats.items():
        out[lang] = {
            part: {"mean": v["mean"].tolist(), "std": v["std"].tolist()}
            for part, v in parts.items()
        }
    return out


def parse_args():
    p = argparse.ArgumentParser(description="Train Flow-DiT generator")
    p.add_argument("--config", type=Path, default=Path("configs/qwen_slp_v2.yaml"))
    p.add_argument("--device", default="auto")
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=0)
    p.add_argument("--window", type=int, default=0)
    p.add_argument("--max_samples", type=int, default=0)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    cfg = load_config(args.config)
    st_cfg = cfg["hierarchical_tokenizer"]
    fd_cfg = cfg["flow_dit"]
    ft_cfg = cfg.get("flow_training", {})
    device = torch.device(
        args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    tokenizer = HierarchicalSignTokenizer.from_checkpoint(
        st_cfg["checkpoint"], device=str(device)
    ).to(device)
    tokenizer.eval()
    ckpt = torch.load(st_cfg["checkpoint"], map_location="cpu", weights_only=False)
    stats = ckpt["stats"]

    language_cfgs = cfg["languages"]
    max_samples = args.max_samples or ft_cfg.get("max_samples", 0)
    min_motion = {
        lang: lcfg.get("min_motion", 0.0) for lang, lcfg in language_cfgs.items()
    }
    train_seq = load_sign_sequences(
        language_cfgs, "train", max_samples=max_samples, min_motion=min_motion
    )
    train_seq, val_seq = split_records(train_seq, val_ratio=ft_cfg.get("val_ratio", 0.1))
    stats = compute_part_stats(train_seq)
    window = args.window or ft_cfg.get("window", 128)
    train_ds = FlowDiTDataset(train_seq, stats, window=window, train=True)
    val_ds = FlowDiTDataset(val_seq, stats, window=window, train=False)
    batch_size = args.batch_size or ft_cfg.get("batch_size", 16)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=ft_cfg.get("num_workers", 0),
        collate_fn=_collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=_collate,
    )

    model = FlowDiT(
        pose_dim=fd_cfg.get("pose_dim", 150),
        d_model=fd_cfg.get("d_model", 384),
        n_heads=fd_cfg.get("n_heads", 8),
        n_layers=fd_cfg.get("n_layers", 8),
        dropout=fd_cfg.get("dropout", 0.1),
        cond_dim=fd_cfg.get("cond_dim", 512),
        semantic_size=st_cfg.get("semantic_codebook_size", 2048),
        kinematic_size=st_cfg.get("kinematic_codebook_size", 2048),
        semantic_levels=st_cfg.get("semantic_levels", 2),
        kinematic_levels=st_cfg.get("kinematic_levels", 2),
    ).to(device)
    print(f"Flow-DiT params: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=ft_cfg.get("lr", 1e-4),
        weight_decay=ft_cfg.get("weight_decay", 1e-4),
    )
    epochs = args.epochs or ft_cfg.get("epochs", 60)
    out_path = args.out or Path(fd_cfg["checkpoint"])
    best_val = float("inf")
    velocity_weight = ft_cfg.get("velocity_weight", 0.05)
    jerk_weight = ft_cfg.get("jerk_weight", 0.1)
    bone_weight = ft_cfg.get("bone_weight", 0.2)
    sigma_min = fd_cfg.get("sigma_min", 0.001)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            pose = batch["pose"].to(device)
            languages = batch["languages"]
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                token_ids = tokenizer.encode(pose)
                plan_ids = {
                    part: {
                        "semantic": token_ids[part]["semantic"],
                        "kinematic": token_ids[part]["kinematic"],
                    }
                    for part in ["body", "lh", "rh"]
                }
            cond = model.condition_encoder(plan_ids, languages)
            losses = flow_matching_loss(
                model,
                pose,
                cond,
                velocity_weight=velocity_weight,
                jerk_weight=jerk_weight,
                bone_weight=bone_weight,
                sigma_min=sigma_min,
            )
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), ft_cfg.get("grad_clip", 1.0))
            optimizer.step()
            total_loss += losses["total"].item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                pose = batch["pose"].to(device)
                token_ids = tokenizer.encode(pose)
                plan_ids = {
                    part: {
                        "semantic": token_ids[part]["semantic"],
                        "kinematic": token_ids[part]["kinematic"],
                    }
                    for part in ["body", "lh", "rh"]
                }
                cond = model.condition_encoder(plan_ids, batch["languages"])
                losses = flow_matching_loss(
                    model,
                    pose,
                    cond,
                    velocity_weight=velocity_weight,
                    jerk_weight=jerk_weight,
                    bone_weight=bone_weight,
                    sigma_min=sigma_min,
                )
                val_loss += losses["total"].item()
        avg_train = total_loss / max(len(train_loader), 1)
        avg_val = val_loss / max(len(val_loader), 1)
        print(f"Epoch {epoch:03d}/{epochs} | train_loss={avg_train:.6f} | val_loss={avg_val:.6f}")
        if avg_val < best_val:
            best_val = avg_val
            model.save(
                out_path,
                extra={
                    "stats": _serialize_stats(stats),
                    "val_loss": best_val,
                    "epoch": epoch,
                },
            )
            print(f"  Best Flow-DiT saved: {out_path}")

    print(f"Done. Best val loss: {best_val:.6f}")


if __name__ == "__main__":
    main()
