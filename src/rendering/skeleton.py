"""Skeleton rendering: COCO-8 body + 21+21 hands, 3D xyz coordinates.
Matches Prompt2Sign skeletalModel.py structure exactly."""

from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

# Body connections (8 points from skeletalModel.py):
# 0=head, 1=neck, 2=LShoulder, 3=LElbow, 4=LWrist,
# 5=RShoulder, 6=RElbow, 7=RWrist
BODY_CONNECTIONS = [
    (0, 1),   # head - neck
    (1, 2),   # neck - LShoulder
    (2, 3),   # LShoulder - LElbow
    (3, 4),   # LElbow - LWrist
    (1, 5),   # neck - RShoulder
    (5, 6),   # RShoulder - RElbow
    (6, 7),   # RElbow - RWrist
]

# Wrist-to-hand: from skeletalModel.py:
# (7, 8, 4) = RWrist -> LH_wrist (point 8)
# (4, 29, 4) = LWrist -> RH_wrist (point 29)
# body_idx, hand_side, hand_idx
WRIST_HAND = [(7, "lh", 0), (4, "rh", 0)]

# Hand bone connections (21 points, 0=wrist)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


def parse_frame(frame: np.ndarray) -> dict:
    """Parse 151-dim frame: body(8*3=24) + LH(21*3=63) + RH(21*3=63) + counter(1)."""
    f = np.asarray(frame).ravel()
    return {
        "body": f[0:24].reshape(8, 3),
        "lh":   f[24:87].reshape(21, 3),
        "rh":   f[87:150].reshape(21, 3),
    }


def render_skeleton_animation(
    pose: np.ndarray, output_path: str | Path,
    fps: int = 25, dark_bg: bool = True,
    title: str = "Sign Language Skeleton", dpi: int = 100,
) -> None:
    T = pose.shape[0]
    all_body = np.array([parse_frame(pose[t])["body"] for t in range(T)])
    all_lh = np.array([parse_frame(pose[t])["lh"] for t in range(T)])
    all_rh = np.array([parse_frame(pose[t])["rh"] for t in range(T)])

    body_xy = all_body[:, :, :2]
    lh_xy = all_lh[:, :, :2]
    rh_xy = all_rh[:, :, :2]

    all_xy = np.concatenate([body_xy.reshape(T, -1, 2),
                              lh_xy.reshape(T, -1, 2),
                              rh_xy.reshape(T, -1, 2)], axis=1)
    finite = np.isfinite(all_xy)
    if not finite.any():
        raise ValueError("No finite coordinates")
    x_vals = all_xy[:, :, 0][finite[:, :, 0]]
    y_vals = all_xy[:, :, 1][finite[:, :, 1]]
    pad = max((x_vals.max() - x_vals.min()) * 0.1,
              (y_vals.max() - y_vals.min()) * 0.1, 0.02)

    bg = "#1a1a2e" if dark_bg else "#ffffff"
    jc = "#00d4ff" if dark_bg else "#e74c3c"
    bc = "#ffffff" if dark_bg else "#2c3e50"

    fig, ax = plt.subplots(figsize=(6, 8), dpi=dpi)
    fig.patch.set_facecolor(bg); ax.set_facecolor(bg)

    body_lines = [(i, j, ax.plot([], [], color=bc, linewidth=2.5, alpha=0.7)[0])
                  for i, j in BODY_CONNECTIONS if i < 8 and j < 8]
    lh_lines = [(i, j, ax.plot([], [], color="#ff6b6b", linewidth=1.2, alpha=0.8)[0])
                for i, j in HAND_CONNECTIONS]
    rh_lines = [(i, j, ax.plot([], [], color="#51cf66", linewidth=1.2, alpha=0.8)[0])
                for i, j in HAND_CONNECTIONS]
    wrist_lines = [(ax.plot([], [], color="#ff6b6b", linewidth=1.5, alpha=0.6)[0],
                    ax.plot([], [], color="#51cf66", linewidth=1.5, alpha=0.6)[0])]

    scatter_body = ax.scatter([], [], s=30, c=jc, alpha=1.0, zorder=5)
    scatter_lh = ax.scatter([], [], s=15, c="#ff6b6b", alpha=0.8, zorder=5)
    scatter_rh = ax.scatter([], [], s=15, c="#51cf66", alpha=0.8, zorder=5)

    ax.set_xlim(x_vals.min() - pad, x_vals.max() + pad)
    ax.set_ylim(y_vals.max() + pad, y_vals.min() - pad)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(title, color="white" if dark_bg else "black", fontsize=10)
    ax.axis("off")

    def update(t: int):
        body, lh, rh = body_xy[t], lh_xy[t], rh_xy[t]
        artists = [scatter_body, scatter_lh, scatter_rh]
        scatter_body.set_offsets(body)
        scatter_lh.set_offsets(lh); scatter_rh.set_offsets(rh)
        for i, j, line in body_lines:
            line.set_data([body[i, 0], body[j, 0]], [body[i, 1], body[j, 1]])
            artists.append(line)
        for i, j, line in lh_lines:
            line.set_data([lh[i, 0], lh[j, 0]], [lh[i, 1], lh[j, 1]])
            artists.append(line)
        for i, j, line in rh_lines:
            line.set_data([rh[i, 0], rh[j, 0]], [rh[i, 1], rh[j, 1]])
            artists.append(line)
        # Wrist-to-hand: RWrist(7)→LH(0), LWrist(4)→RH(0)
        wrist_lines[0][0].set_data([body[7, 0], lh[0, 0]], [body[7, 1], lh[0, 1]])
        wrist_lines[0][1].set_data([body[4, 0], rh[0, 0]], [body[4, 1], rh[0, 1]])
        artists.extend(wrist_lines[0])
        return artists

    anim = FuncAnimation(fig, update, frames=T, interval=1000 / fps, blit=True)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(output_path), writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"Animation saved to {output_path}")
