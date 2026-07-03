#!/usr/bin/env python3
"""Render predicted skeleton sequence as stick-figure animation (MP4/GIF).

Usage:
    python scripts/render_skeleton.py --pose outputs/signllm_csl/pred.npy
    python scripts/render_skeleton.py --pose outputs/signllm_csl/pred.npy --connections connections.json --fps 25
    python scripts/render_skeleton.py --pose outputs/signllm_csl/pred.npy --out demo.mp4

Connection JSON format: {"bones": [[0, 1], [1, 2], ...], "labels": ["nose", "neck", ...]}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter


def parse_frame(frame: np.ndarray, num_joints: int = 128) -> np.ndarray:
    """Parse a frame_dim=385 vector: [extra] + 128*joints * 3(x,y,z).

    Returns (num_joints, 3) array.
    """
    total = frame.shape[0]
    expected = 1 + num_joints * 3
    if total >= expected:
        return frame[1:expected].reshape(num_joints, 3)
    if total % 3 == 0:
        return frame.reshape(-1, 3)
    usable = (total - 1) if (total - 1) % 3 == 0 else (total // 3) * 3
    return frame[1:usable + 1].reshape(-1, 3) if total > usable else frame[:usable].reshape(-1, 3)


def render_video(
    poses: np.ndarray,
    out_path: Path,
    connections: list[tuple[int, int]] | None = None,
    joint_labels: list[str] | None = None,
    fps: int = 25,
    dpi: int = 100,
    figsize: tuple[int, int] = (6, 8),
    point_size: int = 20,
    line_width: float = 1.5,
    title: str = "SignLLM Skeleton",
    dark_bg: bool = True,
) -> None:
    T = poses.shape[0]
    num_joints = 128

    all_joints = np.stack([parse_frame(poses[t], num_joints) for t in range(T)])
    xy = all_joints[:, :, :2]
    finite = np.isfinite(xy)
    if not finite.any():
        raise ValueError("No finite joint coordinates found.")

    x_vals = xy[:, :, 0][finite[:, :, 0]]
    y_vals = xy[:, :, 1][finite[:, :, 1]]
    x_min, x_max = np.percentile(x_vals, [1, 99])
    y_min, y_max = np.percentile(y_vals, [1, 99])
    pad = max((x_max - x_min) * 0.1, (y_max - y_min) * 0.1, 0.02)

    if dark_bg:
        bg_color, joint_color, bone_color, bone_alpha = "#1a1a2e", "#00d4ff", "#ffffff", 0.6
    else:
        bg_color, joint_color, bone_color, bone_alpha = "#ffffff", "#e74c3c", "#2c3e50", 0.5

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)

    bone_lines = []
    if connections:
        for i, j in connections:
            if i < num_joints and j < num_joints:
                line, = ax.plot([], [], color=bone_color, linewidth=line_width, alpha=bone_alpha)
                bone_lines.append((i, j, line))

    scatter = ax.scatter([], [], s=point_size, c=joint_color, alpha=0.9, zorder=5)

    label_texts = []
    if joint_labels and connections:
        key_joints = set()
        for i, j in connections:
            key_joints.add(i)
            key_joints.add(j)
        for idx in sorted(key_joints):
            if idx < len(joint_labels):
                txt = ax.text(0, 0, joint_labels[idx], fontsize=5, color=joint_color,
                             alpha=0.7, ha="center", va="bottom")
                label_texts.append((idx, txt))

    ax.set_xlim(x_min - pad, x_max + pad)
    ax.set_ylim(y_max + pad, y_min - pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, color="white" if dark_bg else "black", fontsize=10)
    ax.axis("off")

    def update(frame_idx: int):
        current = xy[frame_idx]
        scatter.set_offsets(current)
        artists = [scatter]
        for i, j, line in bone_lines:
            line.set_data([current[i, 0], current[j, 0]], [current[i, 1], current[j, 1]])
            artists.append(line)
        for idx, txt in label_texts:
            txt.set_position((current[idx, 0], current[idx, 1] - 0.01))
            artists.append(txt)
        return artists

    anim = FuncAnimation(fig, update, frames=T, interval=1000 / fps, blit=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_path.suffix.lower()

    if suffix == ".gif":
        anim.save(str(out_path), writer=PillowWriter(fps=fps))
    elif suffix in (".mp4", ".mov"):
        try:
            anim.save(str(out_path), writer=FFMpegWriter(fps=fps, bitrate=2000))
        except (FileNotFoundError, RuntimeError):
            print("ffmpeg not found, falling back to GIF")
            anim.save(str(out_path.with_suffix(".gif")), writer=PillowWriter(fps=fps))
    else:
        anim.save(str(out_path), writer=PillowWriter(fps=fps))

    plt.close(fig)
    print(f"Saved animation to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render skeleton sequence as animation.")
    parser.add_argument("--pose", type=Path, required=True, help="Path to pred.npy (T, D) skeleton array.")
    parser.add_argument("--out", type=Path, default=None, help="Output path (.mp4 or .gif).")
    parser.add_argument("--connections", type=Path, default=None, help="JSON file with bone connections.")
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--num_joints", type=int, default=128)
    parser.add_argument("--dark", action="store_true", default=True)
    parser.add_argument("--light", action="store_true")
    parser.add_argument("--title", default="SignLLM Skeleton")
    args = parser.parse_args()

    poses = np.load(args.pose).astype(np.float32)
    if poses.ndim != 2:
        poses = poses.reshape(poses.shape[0], -1)
    print(f"Loaded poses: {poses.shape}")

    connections = None
    joint_labels = None
    if args.connections and args.connections.exists():
        with args.connections.open() as f:
            conn_data = json.load(f)
        connections = [tuple(pair) for pair in conn_data.get("bones", [])]
        joint_labels = conn_data.get("labels", None)
        print(f"Loaded {len(connections)} bone connections")

    out_path = args.out or args.pose.parent / "skeleton.gif"
    bg = not args.light
    render_video(poses, out_path, connections=connections, joint_labels=joint_labels,
                 fps=args.fps, title=args.title, dark_bg=bg)


if __name__ == "__main__":
    main()
