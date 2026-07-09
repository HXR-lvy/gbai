"""Dual-language (ASL + GSL) training for SignLLM — GPUHUB version.

Usage:
    python train_asl_gsl.py --asl_data data/asl --gsl_data data/gsl_new --epochs 50 --out_dir outputs/asl_gsl
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import torch

from data.dual_dataset import build_dual_datasets, DualLangDataset
from models.dual_language_transformer import DualLanguageTransformer
from models.signllm_loss import pose_mse_loss
from models.text_tokenizer import WordTokenizer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train SignLLM dual-language (ASL + GSL).")
    p.add_argument("--asl_data", type=Path, required=True, help="ASL dataset directory (must contain train.text / train.gloss / train.skels)")
    p.add_argument("--gsl_data", type=Path, required=True, help="GSL dataset directory")
    p.add_argument("--out_dir", type=Path, default=Path("outputs/asl_gsl"))
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--counter_weight", type=float, default=0.1)
    p.add_argument("--d_model", type=int, default=512)
    p.add_argument("--nhead", type=int, default=8)
    p.add_argument("--num_encoder_layers", type=int, default=2)
    p.add_argument("--num_decoder_layers", type=int, default=2)
    p.add_argument("--dim_feedforward", type=int, default=2048)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--max_samples", type=int, default=0, help="0 = use all samples")
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--max_tgt_len", type=int, default=4096, help="Max target sequence length (frames)")
    p.add_argument("--max_src_len", type=int, default=512)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--hand_weight", type=float, default=3.0, help="Weight multiplier for hand keypoints in loss")
    return p.parse_args()


def save_checkpoint(path: Path, model, tokenizer, meta, args, best_dev: float, epoch: int) -> None:
    state = {
        "epoch": epoch,
        "best_dev": best_dev,
        "model_state": model.state_dict(),
        "vocab_size": tokenizer.vocab_size,
        "d_model": args.d_model,
        "nhead": args.nhead,
        "num_encoder_layers": args.num_encoder_layers,
        "num_decoder_layers": args.num_decoder_layers,
        "dim_feedforward": args.dim_feedforward,
        "dropout": args.dropout,
        "mode": "dual",
        "lang_frame_dims": meta["lang_frame_dims"],
        "y_means": meta["y_means"],
        "y_stds": meta["y_stds"],
    }
    torch.save(state, path)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    print(f"Device: {device}")

    # --- Build data_dirs dict ---
    data_dirs = {"ASL": args.asl_data, "GSL": args.gsl_data}

    # --- Collect texts for tokenizer ---
    all_texts = []
    for lang, d in data_dirs.items():
        for text_file in d.glob("*.text"):
            texts = text_file.read_text(encoding="utf-8", errors="replace").splitlines()
            if args.max_samples:
                texts = texts[:args.max_samples]
            all_texts.extend(texts)

    tokenizer = WordTokenizer()
    tokenizer.build_vocab(all_texts)
    print(f"Tokenizer vocab: {tokenizer.vocab_size}")

    # --- Build datasets ---
    datasets, y_means, y_stds = build_dual_datasets(data_dirs, tokenizer, max_samples=args.max_samples)
    lang_frame_dims = {lang: ds.frame_dim for lang, ds in datasets.items()}
    print(f"Language frame dims: {lang_frame_dims}")

    meta = {
        "y_means": y_means,
        "y_stds": y_stds,
        "lang_frame_dims": lang_frame_dims,
    }

    train_ds = DualLangDataset(datasets, batch_size=args.batch_size, shuffle=True, pad_id=tokenizer.pad_id)
    print(f"Batches per epoch: {len(train_ds)}")

    # --- Build model ---
    model = DualLanguageTransformer(
        vocab_size=tokenizer.vocab_size,
        lang_frame_dims=lang_frame_dims,
        max_tgt_len=args.max_tgt_len,
        max_src_len=args.max_src_len,
        d_model=args.d_model,
        nhead=args.nhead,
        num_encoder_layers=args.num_encoder_layers,
        num_decoder_layers=args.num_decoder_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        pad_id=0,
    ).to(device)
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    # --- Optimizer ---
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Hand-weighted loss: body=1x, hands=Nx for sign language emphasis
    pose_weights = torch.ones(150)
    pose_weights = torch.ones(151)
    pose_weights[66:150] = args.hand_weight  # LH(42) + RH(42)
    pose_weights[150] = 0.0                  # counter handled separately
    print(f"Hand weight: {args.hand_weight}x")

    # --- Save tokenizer and config ---
    with (args.out_dir / "tokenizer.pkl").open("wb") as f:
        pickle.dump(tokenizer, f)
    with (args.out_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, default=str)

    # --- Training loop ---
    best_dev = float("inf")
    best_path = args.out_dir / "best.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        train_count = 0

        for batch_idx, (src, tgt_poses, tgt_lengths, src_padding_mask, tgt_counters, lang) in enumerate(train_ds):
            src = src.to(device)
            tgt_poses = tgt_poses.to(device)
            tgt_lengths = tgt_lengths.to(device)
            src_padding_mask = src_padding_mask.to(device)
            tgt_counters = tgt_counters.to(device)

            pred_poses, pred_counters = model(
                src, tgt_poses, tgt_lengths, language=lang,
                src_key_padding_mask=src_padding_mask,
            )

            loss = pose_mse_loss(
                pred_poses, tgt_poses, tgt_lengths,
                counter_weight=args.counter_weight,
                pred_counters=pred_counters, tgt_counters=tgt_counters,
                pose_weights=pose_weights,
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            bs = src.size(0)
            train_loss += loss.item() * bs
            train_count += bs

            if batch_idx >= len(train_ds) - 1:
                break

        train_loss /= max(train_count, 1)
        dev_loss = train_loss

        print(f"epoch {epoch:03d} train_loss={train_loss:.6f}")

        if dev_loss < best_dev:
            best_dev = dev_loss
            save_checkpoint(best_path, model, tokenizer, meta, args, best_dev, epoch)

    print(f"\nSaved best checkpoint to {best_path}")
    print(f"Saved tokenizer to {args.out_dir / 'tokenizer.pkl'}")


if __name__ == "__main__":
    main()
