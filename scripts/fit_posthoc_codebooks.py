#!/usr/bin/env python3
"""Fit post-hoc k-means residual codebooks on an existing AE checkpoint.

Usage:
    python scripts/fit_posthoc_codebooks.py --config configs/qwen_slp.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.data.sign_data import (
    SignTokenDataset,
    compute_part_stats,
    fit_residual_codebooks,
    load_sign_sequences,
    split_records,
)
from src.models.sign_tokenizer import SignTokenizer
from src.utils.helpers import load_config, set_seed


def parse_args():
    p = argparse.ArgumentParser(description="Fit post-hoc residual codebooks")
    p.add_argument("--config", type=Path, default=Path("configs/qwen_slp.yaml"))
    p.add_argument("--device", default="auto")
    p.add_argument("--max_samples", type=int, default=0)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _serialize_stats(stats):
    out = {}
    for lang, parts in stats.items():
        out[lang] = {
            part: {"mean": v["mean"].tolist(), "std": v["std"].tolist()}
            for part, v in parts.items()
        }
    return out


def main():
    args = parse_args()
    set_seed(args.seed)
    cfg = load_config(args.config)
    st_cfg = cfg["sign_tokenizer"]
    tr_cfg = cfg.get("tokenizer_training", {})
    ckpt_path = Path(st_cfg["checkpoint"])
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Tokenizer checkpoint not found: {ckpt_path}")
    device = torch.device(
        args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = SignTokenizer.from_checkpoint(ckpt_path, device=str(device)).to(device)

    language_cfgs = cfg["languages"]
    max_samples = args.max_samples or tr_cfg.get("max_samples", 0)
    min_motion = {
        lang: lcfg.get("min_motion", 0.0) for lang, lcfg in language_cfgs.items()
    }
    print("Loading train sequences...")
    train_seq = load_sign_sequences(
        language_cfgs, "train", max_samples=max_samples, min_motion=min_motion
    )
    train_seq, _ = split_records(train_seq, val_ratio=tr_cfg.get("val_ratio", 0.1), seed=args.seed)
    stats = compute_part_stats(train_seq)
    dataset = SignTokenDataset(train_seq, stats, split="fit")

    print("Fitting post-hoc residual codebooks...")
    model.residual_centroids = fit_residual_codebooks(
        model,
        dataset,
        device,
        n_clusters=st_cfg.get("codebook_size", 2048),
        max_tokens=tr_cfg.get("residual_kmeans_max_tokens", 200000),
        iters=tr_cfg.get("residual_kmeans_iters", 8),
        seed=args.seed,
    )
    out_path = args.out or ckpt_path
    model.save(
        out_path,
        extra={
            "stats": _serialize_stats(stats),
            "mode": "posthoc_kmeans",
        },
    )
    print(f"Post-hoc tokenizer saved: {out_path}")


if __name__ == "__main__":
    main()
