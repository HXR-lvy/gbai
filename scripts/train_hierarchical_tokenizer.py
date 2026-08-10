#!/usr/bin/env python3
"""Train the spatio-temporal hierarchical RVQ-VAE tokenizer (Stage 1).

Usage:
    python scripts/train_hierarchical_tokenizer.py --config configs/qwen_slp_v2.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader

from src.data.sign_data import (
    SignTokenDataset,
    SignWindowCollator,
    compute_part_stats,
    load_sign_sequences,
    split_records,
)
from src.models.hierarchical_tokenizer import HierarchicalSignTokenizer
from src.utils.helpers import load_config, set_seed


def parse_args():
    p = argparse.ArgumentParser(description="Train hierarchical RVQ tokenizer")
    p.add_argument("--config", type=Path, default=Path("configs/qwen_slp_v2.yaml"))
    p.add_argument("--device", default="auto")
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=0)
    p.add_argument("--window", type=int, default=0)
    p.add_argument("--max_samples", type=int, default=0)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--stage", choices=["all", "semantic", "kinematic", "articulatory"], default="all")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _serialize_stats(stats):
    out = {}
    for lang, parts in stats.items():
        out[lang] = {}
        for part, v in parts.items():
            out[lang][part] = {
                "mean": v["mean"].tolist() if hasattr(v["mean"], "tolist") else v["mean"],
                "std": v["std"].tolist() if hasattr(v["std"], "tolist") else v["std"],
            }
    return out


def main():
    args = parse_args()
    set_seed(args.seed)
    cfg = load_config(args.config)
    st_cfg = cfg.get("hierarchical_tokenizer", {})
    tr_cfg = cfg.get("tokenizer_training", {})
    device = torch.device(
        args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    language_cfgs = cfg["languages"]
    max_samples = args.max_samples or tr_cfg.get("max_samples", 0)
    min_motion = {
        lang: lcfg.get("min_motion", 0.0)
        for lang, lcfg in language_cfgs.items()
    }
    print("Loading train sequences...")
    train_seq = load_sign_sequences(
        language_cfgs, "train", max_samples=max_samples, min_motion=min_motion
    )
    train_seq, val_seq = split_records(train_seq, val_ratio=tr_cfg.get("val_ratio", 0.1))
    stats = compute_part_stats(train_seq)

    train_ds = SignTokenDataset(train_seq, stats, split="train")
    val_ds = SignTokenDataset(val_seq, stats, split="val")
    window = args.window or tr_cfg.get("window", 128)
    batch_size = args.batch_size or tr_cfg.get("batch_size", 32)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=tr_cfg.get("num_workers", 0),
        collate_fn=SignWindowCollator(window=window, random_crop=True),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=SignWindowCollator(window=window, random_crop=False),
    )

    stage = args.stage
    resume_path = args.resume
    if stage != "all" and stage != "semantic" and not resume_path:
        raise SystemExit(
            f"--resume is required for stage={stage}. "
            "Train semantic first, then resume kinematic/articulatory."
        )

    if resume_path and Path(resume_path).exists():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        stats = ckpt["stats"]
        model = HierarchicalSignTokenizer.from_checkpoint(
            resume_path, device=str(device)
        ).to(device)
        print(f"Resumed tokenizer from {resume_path}")
    else:
        stats = compute_part_stats(train_seq)
        model = HierarchicalSignTokenizer(
            pose_dim=st_cfg.get("pose_dim", 150),
            code_dim=st_cfg.get("code_dim", 128),
            hidden=st_cfg.get("hidden", 256),
            semantic_codebook_size=st_cfg.get("semantic_codebook_size", 2048),
            kinematic_codebook_size=st_cfg.get("kinematic_codebook_size", 2048),
            articulatory_codebook_size=st_cfg.get("articulatory_codebook_size", 2048),
            semantic_levels=st_cfg.get("semantic_levels", 2),
            kinematic_levels=st_cfg.get("kinematic_levels", 2),
            articulatory_levels=st_cfg.get("articulatory_levels", 1),
            ema_decay=st_cfg.get("ema_decay", 0.99),
            commitment_cost=st_cfg.get("commitment_cost", 0.25),
        ).to(device)

    if stage != "all":
        model.set_train_stage(stage)
    print(f"Tokenizer params: {sum(p.numel() for p in model.parameters()):,}")
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable params: {sum(p.numel() for p in trainable_params):,}")

    stage_cfg = tr_cfg.get("stages", {}).get(stage, {}) if stage != "all" else {}
    lr = stage_cfg.get("lr", tr_cfg.get("lr", 1e-3))
    weight_decay = tr_cfg.get("weight_decay", 1e-4)
    optimizer = torch.optim.AdamW(
        trainable_params, lr=lr, weight_decay=weight_decay
    )
    epochs = args.epochs or stage_cfg.get("epochs", tr_cfg.get("epochs", 80))
    early_stop_patience = tr_cfg.get("early_stop_patience", 0)
    velocity_weight = tr_cfg.get("velocity_weight", 0.05)
    jerk_weight = tr_cfg.get("jerk_weight", 0.1)
    bone_weight = tr_cfg.get("bone_weight", 0.2)
    if stage != "all" and args.out is None:
        ckpt_path = Path(st_cfg["checkpoint"])
        out_path = ckpt_path.with_name(f"{ckpt_path.stem}_stage_{stage}.pt")
    else:
        out_path = args.out or Path(st_cfg["checkpoint"])
    best_val = float("inf")
    epochs_no_improve = 0
    max_batch_cap = tr_cfg.get("max_batch_cap", 0)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        max_batch_loss = 0.0
        max_batch_texts = []
        for batch in train_loader:
            pose = batch["pose"].to(device)
            mask = batch["pose_mask"].to(device)
            optimizer.zero_grad(set_to_none=True)
            _, _, loss = model(
                pose,
                mask,
                velocity_weight=velocity_weight,
                jerk_weight=jerk_weight,
                bone_weight=bone_weight,
            )
            loss_value = loss.item()
            if max_batch_cap > 0 and loss_value > max_batch_cap:
                loss = loss * (max_batch_cap / loss_value)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            total_loss += (
                loss_value if max_batch_cap <= 0 else min(loss_value, max_batch_cap)
            )
            if loss_value > max_batch_loss:
                max_batch_loss = loss_value
                max_batch_texts = batch.get("texts", [])[:5]

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                pose = batch["pose"].to(device)
                mask = batch["pose_mask"].to(device)
                _, _, loss = model(
                    pose,
                    mask,
                    velocity_weight=velocity_weight,
                    jerk_weight=jerk_weight,
                    bone_weight=bone_weight,
                )
                val_loss += loss.item()
        avg_train = total_loss / max(len(train_loader), 1)
        avg_val = val_loss / max(len(val_loader), 1)
        print(
            f"Epoch {epoch:03d}/{epochs} | train_loss={avg_train:.6f} | val_loss={avg_val:.6f} | max_batch={max_batch_loss:.3f}"
        )
        if max_batch_texts:
            print("  max_batch_texts: " + " | ".join(max_batch_texts))


        if avg_val < best_val:
            best_val = avg_val
            epochs_no_improve = 0
            model.save(
                out_path,
                extra={
                    "stats": _serialize_stats(stats),
                    "val_loss": best_val,
                    "epoch": epoch,
                    "stage": stage,
                },
            )
            print(f"  Best tokenizer saved: {out_path}")
        else:
            epochs_no_improve += 1

        if early_stop_patience > 0 and epochs_no_improve >= early_stop_patience:
            print(
                f"Early stopping after {epoch} epochs "
                f"(no improvement for {early_stop_patience} epochs)"
            )
            break

    print(f"Done. Best val loss: {best_val:.6f}")


if __name__ == "__main__":
    main()
