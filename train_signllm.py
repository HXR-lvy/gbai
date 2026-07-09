"""Train SignLLM skeleton with Progressive Transformer backbone."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.slp_dataset import collate_batch, load_npz_datasets, RawTextPoseDataset
from data.dual_dataset import build_dual_datasets, DualLangDataset
from models.dual_language_transformer import DualLanguageTransformer

def _detect_split_prefix(data_dir: Path) -> str:
    """Auto-detect the file prefix (train or custom) from .text files."""
    if (data_dir / "train.text").exists():
        return "train"
    text_files = sorted(data_dir.glob("*.text"))
    if not text_files:
        raise FileNotFoundError(f"No .text file found in {data_dir}")
    return text_files[0].stem


from models.progressive_transformer import MLSFProgressiveTransformer, ProgressiveTransformer
from models.signllm_loss import PriorityLearningChannel, RLLoss, compute_batch_rewards, pose_mse_loss
from models.text_tokenizer import WordTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SignLLM skeleton (Progressive Transformer).")
    parser.add_argument("--data", type=Path, default=Path("outputs/phoenix_demo.npz"))
    parser.add_argument("--data_dir", type=Path, default=None, help="Raw phoenix dir; overrides --data if set.")
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/signllm"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--counter_weight", type=float, default=0.1)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--num_encoder_layers", type=int, default=2)
    parser.add_argument("--num_decoder_layers", type=int, default=2)
    parser.add_argument("--dim_feedforward", type=int, default=2048)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--dev_samples", type=int, default=200)
    parser.add_argument("--frame_dim", type=int, default=0)
    parser.add_argument("--mode", choices=["mlsf", "base", "dual"], default="base",
                        help="base=single T2P; mlsf=per-language stub; dual=unified multilingual.")
    parser.add_argument("--dual_data", type=str, default=None,
                        help="Comma-separated lang:path pairs for dual mode, e.g. GSL:phoenix-pre/phoenix,CSL:data_test")
    parser.add_argument("--language", default="GSL", help="Language tag for MLSF mode.")
    parser.add_argument("--use_rl_loss", action="store_true", help="Enable RL loss stub (SignLLM Sec. 4.4).")
    parser.add_argument("--use_plc", action="store_true", help="Enable Priority Learning Channel stub.")
    parser.add_argument("--plc_threshold", type=float, default=0.5)
    parser.add_argument("--rl_eta", type=float, default=1.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--hand_weight", type=float, default=3.0, help="Weight multiplier for hand keypoints in loss")
    return parser.parse_args()


def build_dataloaders_dual(args: argparse.Namespace, tokenizer: WordTokenizer):
    """Build datasets and per-language metadata for dual mode."""
    if not args.dual_data:
        raise ValueError("--dual_data required for dual mode, e.g. GSL:phoenix-pre/phoenix,CSL:data_test")

    data_dirs = {}
    for pair in args.dual_data.split(","):
        lang, path = pair.strip().split(":", 1)
        data_dirs[lang.strip()] = Path(path.strip())

    datasets, y_means, y_stds = build_dual_datasets(data_dirs, tokenizer, max_samples=args.max_samples)
    lang_frame_dims = {lang: ds.frame_dim for lang, ds in datasets.items()}

    meta = {
        "y_means": y_means,
        "y_stds": y_stds,
        "frame_dims": lang_frame_dims,
        "lang_frame_dims": lang_frame_dims,
        "frame_dim": list(lang_frame_dims.values())[0],
    }
    print(f"Dual mode languages: {list(data_dirs.keys())}, frame_dims={lang_frame_dims}")

    train_ds = DualLangDataset(datasets, batch_size=args.batch_size, shuffle=True, pad_id=tokenizer.pad_id)
    return train_ds, meta


def build_dataloaders(args: argparse.Namespace, tokenizer: WordTokenizer) -> tuple[DataLoader, DataLoader, dict]:
    if args.mode == "dual":
        train_ds, meta = build_dataloaders_dual(args, tokenizer)
        dev_loader = None
        return train_ds, dev_loader, meta

    if args.data_dir is not None:
        frame_dim = args.frame_dim
        if frame_dim <= 0:
            raise ValueError("Pass --frame_dim when using --data_dir (e.g. 151 for PHOENIX).")

        split_prefix = _detect_split_prefix(args.data_dir)
        train_raw = RawTextPoseDataset(
            args.data_dir,
            split_prefix,
            tokenizer,
            frame_dim=frame_dim,
            max_samples=args.max_samples,
        )
        all_poses = np.concatenate(train_raw.poses, axis=0)
        y_mean = all_poses.mean(axis=0, keepdims=True).astype(np.float32)
        y_std = np.maximum(all_poses.std(axis=0, keepdims=True).astype(np.float32), 1e-6)

        train_raw.y_mean = y_mean
        train_raw.y_std = y_std
        # Try dev split if available
        dev_split = None
        for candidate in ["dev", "test"]:
            if (args.data_dir / f"{candidate}.text").exists():
                dev_split = candidate
                break
        if dev_split:
            dev_raw = RawTextPoseDataset(
                args.data_dir,
                dev_split,
                tokenizer,
                frame_dim=frame_dim,
                max_samples=args.dev_samples,
                y_mean=y_mean,
                y_std=y_std,
            )
        else:
            # No dev split ? use a subset of train as dev
            import random
            random.seed(42)
            indices = list(range(len(train_raw)))
            random.shuffle(indices)
            dev_indices = indices[:min(args.dev_samples, len(indices))]
            from torch.utils.data import Subset
            dev_raw = Subset(train_raw, dev_indices)
        meta = {"y_mean": y_mean, "y_std": y_std, "frames": 0, "frame_dim": frame_dim}
        train_ds, dev_ds = train_raw, dev_raw
    else:
        train_ds, dev_ds, meta = load_npz_datasets(args.data, tokenizer)

    pad_id = tokenizer.pad_id
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=lambda batch: collate_batch(batch, pad_id),
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=lambda batch: collate_batch(batch, pad_id),
    )
    return train_loader, dev_loader, meta


def build_model(args: argparse.Namespace, vocab_size: int, frame_dim: int) -> torch.nn.Module:
    kwargs = {
        "vocab_size": vocab_size,
        "frame_dim": frame_dim,
        "d_model": args.d_model,
        "nhead": args.nhead,
        "num_encoder_layers": args.num_encoder_layers,
        "num_decoder_layers": args.num_decoder_layers,
        "dim_feedforward": args.dim_feedforward,
        "dropout": args.dropout,
        "pad_id": 0,
    }
    if args.mode == "mlsf":
        return MLSFProgressiveTransformer(languages=[args.language], **kwargs)
    if args.mode == "dual":
        if not hasattr(args, "lang_frame_dims") or not args.lang_frame_dims:
            raise ValueError("lang_frame_dims must be set before build_model in dual mode")
        return DualLanguageTransformer(
            vocab_size=vocab_size,
            lang_frame_dims=args.lang_frame_dims,
            d_model=args.d_model,
            nhead=args.nhead,
            num_encoder_layers=args.num_encoder_layers,
            num_decoder_layers=args.num_decoder_layers,
            dim_feedforward=args.dim_feedforward,
            dropout=args.dropout,
            pad_id=0,
        )
    return ProgressiveTransformer(**kwargs)


def forward_model(
    model: torch.nn.Module,
    src: torch.Tensor,
    tgt_poses: torch.Tensor,
    tgt_lengths: torch.Tensor,
    src_padding_mask: torch.Tensor,
    mode: str,
    language: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if mode == "mlsf":
        return model(src, tgt_poses, tgt_lengths, language=language, src_key_padding_mask=src_padding_mask)
    if mode == "dual":
        return model(src, tgt_poses, tgt_lengths, language=language, src_key_padding_mask=src_padding_mask)
    return model(src, tgt_poses, tgt_lengths, src_key_padding_mask=src_padding_mask)


def evaluate(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    args: argparse.Namespace,
) -> float:
    if loader is None:
        return float("inf")
    model.eval()
    total_loss = 0.0
    count = 0
    with torch.no_grad():
        for batch in loader:
            if args.mode == "dual":
                src, tgt_poses, tgt_lengths, src_padding_mask, tgt_counters, lang = batch
            else:
                src, tgt_poses, tgt_lengths, src_padding_mask, tgt_counters, _, _ = batch
                lang = args.language

            src = src.to(device)
            tgt_poses = tgt_poses.to(device)
            tgt_lengths = tgt_lengths.to(device)
            src_padding_mask = src_padding_mask.to(device)
            tgt_counters = tgt_counters.to(device)

            pred_poses, pred_counters = forward_model(
                model, src, tgt_poses, tgt_lengths, src_padding_mask, args.mode, lang
            )
            loss = pose_mse_loss(
                pred_poses,
                tgt_poses,
                tgt_lengths,
                counter_weight=args.counter_weight,
                pred_counters=pred_counters,
                tgt_counters=tgt_counters,
                pose_weights=pose_weights,
            )
            batch_size = src.size(0)
            total_loss += loss.item() * batch_size
            count += batch_size
    return total_loss / max(count, 1)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    tokenizer: WordTokenizer,
    meta: dict,
    args: argparse.Namespace,
    best_dev: float,
    epoch: int,
) -> None:
    state = {
        "epoch": epoch,
        "best_dev": best_dev,
        "model_state": model.state_dict(),
        "vocab_size": tokenizer.vocab_size,
        "frame_dim": meta.get("frame_dim", 151),
        "d_model": args.d_model,
        "nhead": args.nhead,
        "num_encoder_layers": args.num_encoder_layers,
        "num_decoder_layers": args.num_decoder_layers,
        "dim_feedforward": args.dim_feedforward,
        "dropout": args.dropout,
        "mode": args.mode,
        "language": args.language,
        "y_mean": meta.get("y_mean", np.zeros((1, 1), dtype=np.float32)),
        "y_std": meta.get("y_std", np.ones((1, 1), dtype=np.float32)),
    }
    if args.mode == "dual":
        state["lang_frame_dims"] = args.lang_frame_dims
        state["y_means"] = args.y_means
        state["y_stds"] = args.y_stds
    torch.save(state, path)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    # --- Collect texts for tokenizer ---
    if args.mode == "dual":
        if not args.dual_data:
            raise ValueError("--dual_data required for dual mode")
        all_texts = []
        for pair in args.dual_data.split(","):
            lang, path = pair.strip().split(":", 1)
            data_dir = Path(path.strip())
            for text_file in data_dir.glob("*.text"):
                texts = text_file.read_text(encoding="utf-8", errors="replace").splitlines()
                if args.max_samples:
                    texts = texts[:args.max_samples]
                all_texts.extend(texts)
        train_texts = all_texts
    elif args.data_dir is not None:
        split_prefix = _detect_split_prefix(args.data_dir)
        text_path = args.data_dir / f"{split_prefix}.text"
        train_texts = text_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if args.max_samples:
            train_texts = train_texts[:args.max_samples]
    else:
        npz = np.load(args.data, allow_pickle=True)
        train_texts = npz["train_texts"].astype(str).tolist()

    tokenizer = WordTokenizer()
    tokenizer.build_vocab(train_texts)

    # --- Build data ---
    train_loader, dev_loader, meta = build_dataloaders(args, tokenizer)

    # For dual mode, store frame_dims on args for build_model
    if args.mode == "dual":
        args.lang_frame_dims = meta.get("lang_frame_dims", {})
        args.y_means = meta.get("y_means", {})
        args.y_stds = meta.get("y_stds", {})

    model = build_model(args, tokenizer.vocab_size, meta.get("frame_dim", 151)).to(device)

    pose_weights = torch.ones(frame_dim)
    pose_weights[66:150] = args.hand_weight
    pose_weights[150] = 0.0

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    rl_loss_fn = RLLoss(eta=args.rl_eta)
    plc = PriorityLearningChannel(reward_threshold=args.plc_threshold)

    print(f"Hand weight: {args.hand_weight}x, frame_dim={frame_dim_val}")

    best_dev = float("inf")
    fdv = meta.get("frame_dim", args.frame_dim or 151)
    print(f"Hand weight: {args.hand_weight}x, frame_dim={fdv}")
    best_path = args.out_dir / "best.pt"

    with (args.out_dir / "tokenizer.pkl").open("wb") as handle:
        pickle.dump(tokenizer, handle)

    # Build config with dual-specific fields
    config_dict = vars(args).copy()
    if args.mode == "dual":
        config_dict["lang_frame_dims"] = args.lang_frame_dims
        config_dict["y_means_serializable"] = {k: v.tolist() for k, v in args.y_means.items()}
        config_dict["y_stds_serializable"] = {k: v.tolist() for k, v in args.y_stds.items()}
    with (args.out_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config_dict, handle, indent=2, default=str)

    print(f"device={device} vocab={tokenizer.vocab_size}")
    if isinstance(train_loader, DataLoader):
        print(f"train_batches={len(train_loader)} dev_batches={len(dev_loader)}")
    else:
        print(f"dual_mode batches_per_epoch={len(train_loader)}")
    print(f"params={sum(p.numel() for p in model.parameters()):,}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        train_count = 0
        skipped_batches = 0

        # Dual mode: train_loader is DualLangDataset (iterable)
        # Non-dual: train_loader is DataLoader
        train_iter = iter(train_loader) if args.mode == "dual" else train_loader

        for batch_idx, batch in enumerate(train_iter):
            if args.mode == "dual":
                src, tgt_poses, tgt_lengths, src_padding_mask, tgt_counters, lang = batch
            else:
                src, tgt_poses, tgt_lengths, src_padding_mask, tgt_counters, _, _ = batch
                lang = args.language

            src = src.to(device)
            tgt_poses = tgt_poses.to(device)
            tgt_lengths = tgt_lengths.to(device)
            src_padding_mask = src_padding_mask.to(device)
            tgt_counters = tgt_counters.to(device)

            pred_poses, pred_counters = forward_model(
                model, src, tgt_poses, tgt_lengths, src_padding_mask, args.mode, lang
            )

            if args.use_rl_loss or args.use_plc:
                per_sample_mse, rewards = compute_batch_rewards(pred_poses, tgt_poses, tgt_lengths)
                if args.use_plc and plc.should_skip_batch(rewards):
                    skipped_batches += 1
                    continue
                pose_loss = pose_mse_loss(
                    pred_poses, tgt_poses, tgt_lengths,
                    counter_weight=args.counter_weight,
                    pred_counters=pred_counters, tgt_counters=tgt_counters,
                    pose_weights=pose_weights,
                )
                loss = rl_loss_fn(per_sample_mse, rewards) if args.use_rl_loss else pose_loss
            else:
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

            batch_size = src.size(0)
            train_loss += loss.item() * batch_size
            train_count += batch_size

            if args.mode == "dual" and batch_idx >= len(train_loader) - 1:
                break

        train_loss /= max(train_count, 1)

        # Dev evaluation
        if args.mode == "dual" or dev_loader is not None:
            dev_loss = evaluate(model, dev_loader, device, args)
        else:
            dev_loss = train_loss

        skip_info = f" skipped={skipped_batches}" if args.use_plc else ""
        print(f"epoch {epoch:03d} train_loss={train_loss:.6f} dev_loss={dev_loss:.6f}{skip_info}")

        if dev_loss < best_dev:
            best_dev = dev_loss
            save_checkpoint(best_path, model, tokenizer, meta, args, best_dev, epoch)

    print(f"Saved checkpoint to {best_path}")
    print(f"Saved tokenizer to {args.out_dir / 'tokenizer.pkl'}")


if __name__ == "__main__":
    main()
