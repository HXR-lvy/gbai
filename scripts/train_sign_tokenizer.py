#!/usr/bin/env python3
"""Train the three-part VQ-VAE sign tokenizer (Stage 1).

Usage:
    python scripts/train_sign_tokenizer.py --config configs/qwen_slp.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.sign_data import (
    SignTokenDataset,
    SignWindowCollator,
    compute_part_stats,
    fit_mean_codebooks,
    load_sign_sequences,
    split_records,
)
from src.models.sign_tokenizer import SignTokenizer
from src.utils.helpers import load_config, set_seed


def parse_args():
    p = argparse.ArgumentParser(description="Train sign VQ-VAE tokenizer")
    p.add_argument("--config", type=Path, default=Path("configs/qwen_slp.yaml"))
    p.add_argument("--device", default="auto")
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=0)
    p.add_argument("--window", type=int, default=0)
    p.add_argument("--max_samples", type=int, default=0)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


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
        new_c.scatter_add_(
            0, assign.unsqueeze(1).expand(-1, data.size(1)), data
        )
        count.scatter_add_(
            0, assign, torch.ones(data.size(0), device=data.device)
        )
        empty = count < 1
        if empty.any():
            n_empty = int(empty.sum().item())
            repl = torch.randint(
                0, data.size(0), (n_empty,), device=data.device
            )
            new_c[empty] = data[repl]
            count[empty] = 1.0
        centroids = F.normalize(
            new_c / count.unsqueeze(1).clamp(min=1.0), dim=-1
        )
    return centroids


def _fit_residual_codebooks(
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
        out[name] = _kmeans_unit(
            data.to(device), n_clusters, iters=iters, seed=seed
        ).cpu()
    return out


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
    st_cfg = cfg.get("sign_tokenizer", {})
    tr_cfg = cfg.get("tokenizer_training", {})
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))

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
    mean_centroids = fit_mean_codebooks(
        train_seq,
        stats,
        n_clusters=st_cfg.get("mean_codebook_size", 512),
    )

    train_ds = SignTokenDataset(train_seq, stats, split="train")
    val_ds = SignTokenDataset(val_seq, stats, split="val")
    window = args.window or tr_cfg.get("window", 128)
    batch_size = args.batch_size or tr_cfg.get("batch_size", 64)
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

    model = SignTokenizer(
        codebook_size=st_cfg.get("codebook_size", 512),
        code_dim=st_cfg.get("code_dim", 256),
        hidden=st_cfg.get("hidden", 256),
        downsample=st_cfg.get("downsample", 8),
        pose_dim=st_cfg.get("pose_dim", 150),
        mean_codebook_size=st_cfg.get("mean_codebook_size", 512),
        ema_decay=st_cfg.get("ema_decay", 0.999),
        commitment_cost=st_cfg.get("commitment_cost", 0.05),
    ).to(device)
    model.mean_centroids = {
        name: torch.as_tensor(centroids, dtype=torch.float32)
        for name, centroids in mean_centroids.items()
    }
    print(f"Tokenizer params: {sum(p.numel() for p in model.parameters()):,}")

    lr = tr_cfg.get("lr", 1e-3)
    weight_decay = tr_cfg.get("weight_decay", 1e-4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    epochs = args.epochs or tr_cfg.get("epochs", 80)
    early_stop_patience = tr_cfg.get("early_stop_patience", 0)
    quantize_from_epoch = tr_cfg.get("quantize_from_epoch", 3)
    quantize_lr = tr_cfg.get("quantize_lr", 1e-4)
    posthoc_kmeans = tr_cfg.get("posthoc_kmeans", True)
    residual_kmeans_max_tokens = tr_cfg.get("residual_kmeans_max_tokens", 200000)
    residual_kmeans_iters = tr_cfg.get("residual_kmeans_iters", 8)
    velocity_weight = tr_cfg.get("velocity_weight", 0.1)
    out_path = args.out or Path(st_cfg["checkpoint"])
    best_val = float("inf")
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        quantize = (not posthoc_kmeans) and epoch >= quantize_from_epoch
        if (not posthoc_kmeans) and epoch == quantize_from_epoch:
            for group in optimizer.param_groups:
                group["lr"] = quantize_lr
            print(f"Quantization starts: lr -> {quantize_lr}")
        total_loss = 0.0
        for batch in train_loader:
            pose = batch["pose"].to(device)
            mask = batch["pose_mask"].to(device)
            optimizer.zero_grad(set_to_none=True)
            _, _, loss = model(
                pose, mask, velocity_weight=velocity_weight, quantize=quantize
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                pose = batch["pose"].to(device)
                mask = batch["pose_mask"].to(device)
                _, _, loss = model(
                    pose, mask, velocity_weight=velocity_weight, quantize=quantize
                )
                val_loss += loss.item()
        avg_train = total_loss / max(len(train_loader), 1)
        avg_val = val_loss / max(len(val_loader), 1)
        print(f"Epoch {epoch:03d}/{epochs} | train_loss={avg_train:.6f} | val_loss={avg_val:.6f}")

        if avg_val < best_val:
            best_val = avg_val
            epochs_no_improve = 0
            model.save(
                out_path,
                extra={
                    "stats": _serialize_stats(stats),
                    "val_loss": best_val,
                    "epoch": epoch,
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

    if posthoc_kmeans:
        print("Fitting post-hoc residual codebooks...")
        model.residual_centroids = _fit_residual_codebooks(
            model,
            train_ds,
            device,
            n_clusters=st_cfg.get("codebook_size", 2048),
            max_tokens=residual_kmeans_max_tokens,
            iters=residual_kmeans_iters,
            seed=args.seed,
        )
        model.save(
            out_path,
            extra={
                "stats": _serialize_stats(stats),
                "val_loss": best_val,
                "epoch": epoch,
                "mode": "posthoc_kmeans",
            },
        )
        print(f"Post-hoc tokenizer saved: {out_path}")

    print(f"Done. Best val loss: {best_val:.6f}")


if __name__ == "__main__":
    main()
