"""Inference for SignLLM skeleton (Progressive Transformer)."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter

from models.progressive_transformer import MLSFProgressiveTransformer, ProgressiveTransformer
from models.dual_language_transformer import DualLanguageTransformer
from models.text_tokenizer import WordTokenizer


def pose_to_points(frame: np.ndarray) -> np.ndarray:
    if (frame.size - 1) % 3 == 0:
        values = frame[1:]
    else:
        values = frame[: (frame.size // 3) * 3]
    return values.reshape(-1, 3)


def render_gif(pose: np.ndarray, out_path: Path, max_joints: int = 50, fps: int = 12) -> None:
    points = np.stack([pose_to_points(frame)[:max_joints] for frame in pose])
    xy = points[:, :, :2]
    finite = np.isfinite(xy)
    if not finite.any():
        raise ValueError("Predicted pose does not contain finite points.")

    x_values = xy[:, :, 0][finite[:, :, 0]]
    y_values = xy[:, :, 1][finite[:, :, 1]]
    x_min, x_max = np.percentile(x_values, [1, 99])
    y_min, y_max = np.percentile(y_values, [1, 99])
    pad_x = max((x_max - x_min) * 0.15, 1e-3)
    pad_y = max((y_max - y_min) * 0.15, 1e-3)

    fig, ax = plt.subplots(figsize=(5, 5))
    scatter = ax.scatter([], [], s=16)
    line, = ax.plot([], [], linewidth=0.8, alpha=0.45)
    ax.set_xlim(x_min - pad_x, x_max + pad_x)
    ax.set_ylim(y_max + pad_y, y_min - pad_y)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("SignLLM text-to-pose")
    ax.axis("off")

    def update(index: int):
        current = xy[index]
        scatter.set_offsets(current)
        line.set_data(current[:, 0], current[:, 1])
        return scatter, line

    animation = FuncAnimation(fig, update, frames=pose.shape[0], interval=1000 / fps, blit=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    animation.save(out_path, writer=PillowWriter(fps=fps))
    plt.close(fig)


def load_checkpoint(path: Path, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def build_model_from_checkpoint(checkpoint: dict) -> torch.nn.Module:
    kwargs = {
        "vocab_size": int(checkpoint["vocab_size"]),
        "frame_dim": int(checkpoint.get("frame_dim", 151)),
        "d_model": int(checkpoint["d_model"]),
        "nhead": int(checkpoint["nhead"]),
        "num_encoder_layers": int(checkpoint["num_encoder_layers"]),
        "num_decoder_layers": int(checkpoint["num_decoder_layers"]),
        "dim_feedforward": int(checkpoint["dim_feedforward"]),
        "dropout": float(checkpoint.get("dropout", 0.0)),
        "pad_id": 0,
    }
    mode = checkpoint.get("mode", "base")
    if mode == "dual":
        lang_frame_dims = checkpoint["lang_frame_dims"]
        model = DualLanguageTransformer(
            vocab_size=int(checkpoint["vocab_size"]),
            lang_frame_dims=lang_frame_dims,
            d_model=int(checkpoint["d_model"]),
            nhead=int(checkpoint["nhead"]),
            num_encoder_layers=int(checkpoint["num_encoder_layers"]),
            num_decoder_layers=int(checkpoint["num_decoder_layers"]),
            dim_feedforward=int(checkpoint["dim_feedforward"]),
            dropout=float(checkpoint.get("dropout", 0.0)),
            pad_id=0,
        )
    elif mode == "mlsf":
        language = checkpoint.get("language", "GSL")
        model = MLSFProgressiveTransformer(languages=[language], **kwargs)
    else:
        model = ProgressiveTransformer(**kwargs)
    model.load_state_dict(checkpoint["model_state"])
    return model


def trim_pose_by_counter(
    poses: np.ndarray,
    counters: np.ndarray,
    counter_threshold: float = 0.99,
) -> tuple[np.ndarray, int]:
    end = poses.shape[0]
    for index, value in enumerate(counters):
        if value >= counter_threshold:
            end = index + 1
            break
    end = max(end, 1)
    return poses[:end], end


def run_inference(
    model: torch.nn.Module,
    tokenizer: WordTokenizer,
    text: str,
    device: torch.device,
    max_len: int,
    mode: str,
    language: str,
    use_gt_counter: bool,
    gt_length: int | None,
    counter_threshold: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    src_ids = tokenizer.encode(text)
    if not src_ids:
        raise ValueError("Input text produced an empty token sequence.")

    src = torch.tensor(src_ids, dtype=torch.long, device=device).unsqueeze(0)
    src_padding_mask = src.eq(tokenizer.pad_id)

    model.eval()
    with torch.no_grad():
        if mode in ("mlsf", "dual"):
            poses, counters = model.generate(
                src,
                max_len=max_len,
                language=language,
                src_key_padding_mask=src_padding_mask,
                use_gt_counter=use_gt_counter,
                gt_length=gt_length,
            )
        else:
            poses, counters = model.generate(
                src,
                max_len=max_len,
                src_key_padding_mask=src_padding_mask,
                use_gt_counter=use_gt_counter,
                gt_length=gt_length,
            )

    pose_np = poses[0].cpu().numpy()
    counter_np = counters[0, :, 0].cpu().numpy()
    if not use_gt_counter:
        pose_np, effective_len = trim_pose_by_counter(pose_np, counter_np, counter_threshold)
    else:
        effective_len = pose_np.shape[0]
    return pose_np, counter_np[:effective_len], effective_len


def denormalize_pose(pose: np.ndarray, y_mean: np.ndarray, y_std: np.ndarray) -> np.ndarray:
    mean = np.asarray(y_mean).reshape(1, -1)
    std = np.asarray(y_std).reshape(1, -1)
    return pose * std + mean


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SignLLM Progressive Transformer inference.")
    parser.add_argument("--text", required=True)
    parser.add_argument("--ckpt", type=Path, default=Path("outputs/signllm/best.pt"))
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/signllm"))
    parser.add_argument("--gif", type=Path, default=Path("outputs/signllm/demo.gif"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument(
        "--use_gt_counter",
        action="store_true",
        help="Drive decoding with linear counter (Saunders ECCV 2020 stable inference).",
    )
    parser.add_argument("--gt_length", type=int, default=0, help="Sequence length when --use_gt_counter is set.")
    parser.add_argument("--counter_threshold", type=float, default=0.99)
    parser.add_argument("--language", default=None, help="Language tag for dual/mlsf mode; defaults to checkpoint value.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    checkpoint = load_checkpoint(args.ckpt, device)

    tokenizer_path = args.tokenizer or args.ckpt.parent / "tokenizer.pkl"
    with tokenizer_path.open("rb") as handle:
        tokenizer = pickle.load(handle)

    model = build_model_from_checkpoint(checkpoint).to(device)
    mode = checkpoint.get("mode", "base")
    language = args.language or checkpoint.get("language", "GSL")

    gt_length = args.gt_length if args.gt_length > 0 else args.max_len
    if args.use_gt_counter and gt_length <= 1:
        raise ValueError("--gt_length must be > 1 when --use_gt_counter is enabled.")

    pose_norm, counters, effective_len = run_inference(
        model=model,
        tokenizer=tokenizer,
        text=args.text,
        device=device,
        max_len=args.max_len,
        mode=mode,
        language=language,
        use_gt_counter=args.use_gt_counter,
        gt_length=gt_length if args.use_gt_counter else None,
        counter_threshold=args.counter_threshold,
    )

    # Handle per-language normalization for dual mode
    if mode == "dual" and "y_means" in checkpoint:
        y_mean = checkpoint["y_means"][language]
        y_std = checkpoint["y_stds"][language]
    else:
        y_mean = checkpoint["y_mean"]
        y_std = checkpoint["y_std"]
    pose = denormalize_pose(pose_norm, y_mean, y_std)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = args.out_dir / "pred.npy"
    counter_path = args.out_dir / "pred_counters.npy"
    np.save(pred_path, pose.astype(np.float32))
    np.save(counter_path, counters.astype(np.float32))
    meta_path = args.out_dir / "metadata.txt"
    meta_path.write_text(f"language: {language}\ntext: {args.text}\nmode: {mode}\nframes: {effective_len}\n", encoding="utf-8")
    render_gif(pose, args.gif)

    print(f"Input text: {args.text}")
    print(f"Mode: {mode} language: {language}")
    print(f"Predicted frames: {effective_len} (shape {pose.shape})")
    print(f"Final counter: {counters[-1]:.4f}")
    print(f"Saved prediction to {pred_path}")
    print(f"Saved counters to {counter_path}")
    print(f"Saved animation to {args.gif}")


if __name__ == "__main__":
    main()
    print(f"Saved metadata to {meta_path}")
