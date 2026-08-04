#!/usr/bin/env python3
"""Training entry point for cloud GPU.

Usage:
    python scripts/train.py --config configs/cloud_4090.yaml
    python scripts/train.py --config configs/cloud_4090.yaml --resume outputs/cloud/checkpoints/latest.pt
    python scripts/train.py --config configs/cloud_4090.yaml --max_samples 500 --device cuda:0
"""

from __future__ import annotations

import argparse
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader

from src.data.dataset import build_datasets, collate_sign_batch
from src.models.text_encoder import MultilingualTextEncoder
from src.models.backbone import DiffusionTransformer
from src.models.diffusion import GaussianDiffusion
from src.training.trainer import DiffusionTrainer
from src.utils.helpers import load_config, set_seed, get_device


def parse_args():
    p = argparse.ArgumentParser(description="Train sign language diffusion model")
    p.add_argument("--config", type=Path, default=Path("configs/cloud_4090.yaml"))
    p.add_argument("--device", default="auto")
    p.add_argument("--max_samples", type=int, default=0, help="Limit samples per language (0 = all)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", type=Path, default=None, help="Resume from checkpoint")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    cfg = load_config(args.config)
    device = get_device(args.device)

    print(f"Device: {device}")
    print(f"Config: {args.config}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    # Build text encoder
    te_cfg = cfg.get("text_encoder", {})
    text_encoder = MultilingualTextEncoder(
        model_name=te_cfg.get("model_name", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
        output_dim=cfg["model"]["text_dim"],
        freeze=te_cfg.get("freeze", True),
    )
    text_encoder.to(device)

    # Build model
    model_cfg = cfg["model"]
    backbone = DiffusionTransformer(
        pose_dim=model_cfg["pose_dim"],
        text_dim=model_cfg["text_dim"],
        d_model=model_cfg["d_model"],
        nhead=model_cfg["nhead"],
        num_layers=model_cfg["num_layers"],
        dim_feedforward=model_cfg["dim_feedforward"],
        dropout=model_cfg["dropout"],
    )

    diff_cfg = cfg["diffusion"]
    diffusion = GaussianDiffusion(
        denoiser=backbone,
        timesteps=diff_cfg["timesteps"],
        beta_start=diff_cfg["beta_start"],
        beta_end=diff_cfg["beta_end"],
        schedule=diff_cfg["schedule"],
        pose_dim=model_cfg["pose_dim"],
    )
    diffusion.to(device)

    print(f"Trainable params: {sum(p.numel() for p in diffusion.parameters() if p.requires_grad):,}")

    # Build datasets
    lang_cfgs = cfg["languages"]
    train_ds = build_datasets(lang_cfgs, "train", args.max_samples)
    dev_ds = build_datasets(lang_cfgs, "dev", args.max_samples)

    train_loaders = {}
    for lang, ds in train_ds.items():
        train_loaders[lang] = DataLoader(
            ds,
            batch_size=cfg["training"]["batch_size"],
            shuffle=True,
            num_workers=cfg["training"]["num_workers"],
            collate_fn=collate_sign_batch,
            pin_memory=True,
        )

    # Trainer
    trainer = DiffusionTrainer(
        config=cfg,
        diffusion=diffusion,
        text_encoder=text_encoder,
        train_loaders=train_loaders,
        dev_datasets=dev_ds,
        device=device,
    )

    # Resume if requested
    if args.resume:
        print(f"Resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        diffusion.load_state_dict(ckpt["diffusion_state"])
        text_encoder.load_state_dict(ckpt.get("text_encoder_state", {}))
        trainer.optimizer.load_state_dict(ckpt.get("optimizer_state", {}))
        if "scaler_state" in ckpt and trainer.scaler is not None:
            trainer.scaler.load_state_dict(ckpt["scaler_state"])
        trainer.current_epoch = ckpt.get("epoch", 0)
        trainer.best_dev_loss = ckpt.get("best_dev_loss", float("inf"))
        trainer.best_vlm_score = ckpt.get("best_vlm_score", -float("inf"))
        print(f"  Resumed at epoch {trainer.current_epoch}, best_dev_loss={trainer.best_dev_loss:.6f}")

    # Graceful shutdown handler (cloud preemption)
    def shutdown(sig, frame):
        print("\nReceived interrupt signal. Saving checkpoint...")
        trainer.save_checkpoint("interrupt.pt")
        print("Checkpoint saved. Exiting.")
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # Train
    remaining = cfg["training"]["epochs"] - trainer.current_epoch
    trainer.train(
        epochs=cfg["training"]["epochs"],
        vlm_eval_freq=cfg["training"].get("vlm_eval_freq", 5),
        vlm_eval_samples=cfg["training"].get("vlm_eval_samples", 20),
    )


if __name__ == "__main__":
    main()
