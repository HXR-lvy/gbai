#!/usr/bin/env python3
"""Render upper-body + hands skeleton for MediaPipe-style keypoints (no face).

frame_dim = 27*3 + 21*3 + 21*3 + 1(counter) = 208

Order: body_xy(27*2) body_scores(27) lh_xy(21*2) rh_xy(21*2) lh_scores(21) rh_scores(21) counter(1)

Usage:
    python scripts/render_upper_body.py --pose outputs/asl_gsl/pred.npy --out demo.gif
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter


# MediaPipe upper-body bone connections (indices within 27 body keypoints)
# Based on MediaPipe Pose: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
BODY_BONES = [
    (0, 1), (1, 2), (2, 3), (3, 7),          # nose -> left eye -> left ear
    (0, 4), (4, 5), (5, 6), (6, 8),           # nose -> right eye -> right ear
    (9, 10),                                    # mouth
    (11, 12),                                   # shoulders
    (11, 13), (13, 15),                         # left arm
    (12, 14), (14, 16),                         # right arm
    (11, 23), (12, 24), (23, 24),              # torso
    (15, 17), (15, 19), (15, 21), (17, 19),    # left hand (palm + thumb)
    (16, 18), (16, 20), (16, 22), (18, 20),    # right hand
]

# MediaPipe hand bone connections (21 keypoints per hand)
HAND_BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),             # index
    (0, 9), (9, 10), (10, 11), (11, 12),        # middle
    (0, 13), (13, 14), (14, 15), (15, 16),      # ring
    (0, 17), (17, 18), (18, 19), (19, 20),      # pinky
    (5, 9), (9, 13), (13, 17),                  # palm base
]


def parse_frame_208(frame: np.ndarray) -> dict:
    """Parse 208-dim frame into body and hand points."""
    body_xy = frame[0:54].reshape(27, 2)         # 27 * 2
    body_scores = frame[54:81]                    # 27 scores
    lh_xy = frame[81:123].reshape(21, 2)          # 21 * 2
    rh_xy = frame[123:165].reshape(21, 2)         # 21 * 2
    lh_scores = frame[165:186]                    # 21 scores
    rh_scores = frame[186:207]                    # 21 scores
    # frame[207] is counter, skip

    return {
        "body": body_xy,
        "body_scores": body_scores,
        "lh": lh_xy,
        "lh_scores": lh_scores,
        "rh": rh_xy,
        "rh_scores": rh_scores,
    }


def render_upper_body(
    poses: np.ndarray,
    out_path: Path,
    fps: int = 25,
    dark_bg: bool = True,
) -> None:
    T = poses.shape[0]
    all_body = []
    all_lh = []
    all_rh = []

    for t in range(T):
        kp = parse_frame_208(poses[t])
        all_body.append(kp["body"])
        all_lh.append(kp["lh"])
        all_rh.append(kp["rh"])

    all_body = np.stack(all_body)  # (T, 27, 2)
    all_lh = np.stack(all_lh)      # (T, 21, 2)
    all_rh = np.stack(all_rh)      # (T, 21, 2)

    # Compute bounds
    all_xy = np.concatenate([all_body.reshape(T, -1, 2), all_lh.reshape(T, -1, 2), all_rh.reshape(T, -1, 2)], axis=1)
    finite = np.isfinite(all_xy)
    x_vals = all_xy[:, :, 0][finite[:, :, 0]]
    y_vals = all_xy[:, :, 1][finite[:, :, 1]]
    if x_vals.size == 0:
        raise ValueError("No finite coordinates found")
    x_min, x_max = np.percentile(x_vals, [1, 99])
    y_min, y_max = np.percentile(y_vals, [1, 99])
    pad = max((x_max - x_min) * 0.1, (y_max - y_min) * 0.1, 0.02)

    bg = "#1a1a2e" if dark_bg else "#ffffff"
    jc = "#00d4ff" if dark_bg else "#e74c3c"
    bc = "#ffffff" if dark_bg else "#2c3e50"

    fig, ax = plt.subplots(figsize=(6, 8), dpi=100)
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)

    # Body bones
    body_lines = []
    for i, j in BODY_BONES:
        if i < 27 and j < 27:
            line, = ax.plot([], [], color=bc, linewidth=1.5, alpha=0.6)
            body_lines.append((i, j, line))

    # Hand bones
    lh_lines = []
    rh_lines = []
    for i, j in HAND_BONES:
        line_l, = ax.plot([], [], color="#ff6b6b", linewidth=1.0, alpha=0.7)
        lh_lines.append((i, j, line_l))
        line_r, = ax.plot([], [], color="#51cf66", linewidth=1.0, alpha=0.7)
        rh_lines.append((i, j, line_r))

    scatter_body = ax.scatter([], [], s=20, c=jc, alpha=0.9, zorder=5)
    scatter_lh = ax.scatter([], [], s=12, c="#ff6b6b", alpha=0.7, zorder=5)
    scatter_rh = ax.scatter([], [], s=12, c="#51cf66", alpha=0.7, zorder=5)

    ax.set_xlim(x_min - pad, x_max + pad)
    ax.set_ylim(y_max + pad, y_min - pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("SignLLM Upper Body", color="white" if dark_bg else "black", fontsize=10)
    ax.axis("off")

    def update(t: int):
        body = all_body[t]
        lh = all_lh[t]
        rh = all_rh[t]

        artists = []
        scatter_body.set_offsets(body)
        artists.append(scatter_body)
        scatter_lh.set_offsets(lh)
        artists.append(scatter_lh)
        scatter_rh.set_offsets(rh)
        artists.append(scatter_rh)

        for i, j, line in body_lines:
            line.set_data([body[i, 0], body[j, 0]], [body[i, 1], body[j, 1]])
            artists.append(line)
        for i, j, line in lh_lines:
            line.set_data([lh[i, 0], lh[j, 0]], [lh[i, 1], lh[j, 1]])
            artists.append(line)
        for i, j, line in rh_lines:
            line.set_data([rh[i, 0], rh[j, 0]], [rh[i, 1], rh[j, 1]])
            artists.append(line)

        return artists

    anim = FuncAnimation(fig, update, frames=T, interval=1000 / fps, blit=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(out_path), writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"Saved animation to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render upper-body skeleton animation.")
    parser.add_argument("--pose", type=Path, required=True, help="Path to pred.npy (T, 208) skeleton array.")
    parser.add_argument("--out", type=Path, default=None, help="Output path (.gif or .mp4).")
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--dark", action="store_true", default=True)
    parser.add_argument("--light", action="store_true")
    args = parser.parse_args()

    poses = np.load(args.pose).astype(np.float32)
    if poses.ndim != 2:
        poses = poses.reshape(poses.shape[0], -1)
    print(f"Loaded poses: {poses.shape}")

    out_path = args.out or args.pose.parent / "upper_body.gif"
    render_upper_body(poses, out_path, fps=args.fps, dark_bg=not args.light)


if __name__ == "__main__":
    main()
