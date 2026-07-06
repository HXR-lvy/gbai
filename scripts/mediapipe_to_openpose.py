#!/usr/bin/env python3
"""Convert 151-dim MediaPipe pose to OpenPose BODY_25 + hands, render skeleton images.

MediaPipe 33 body → OpenPose 25 body + 21 LH + 21 RH hands.

Usage:
    from mediapipe_to_openpose import mediapipe_to_openpose, render_openpose_frame
"""

from __future__ import annotations

import numpy as np
import cv2


# ── MediaPipe (33) → OpenPose BODY_25 mapping ──
# Keys: OpenPose index, Values: MediaPipe index (or -1 for computed)
MEDIAPIPE_TO_OPENPOSE = {
    0: 0,    # Nose
    1: -1,   # Neck → computed: midpoint of shoulders
    2: 12,   # RShoulder
    3: 14,   # RElbow
    4: 16,   # RWrist
    5: 11,   # LShoulder
    6: 13,   # LElbow
    7: 15,   # LWrist
    8: -1,   # MidHip → computed: midpoint of hips
    9: 24,   # RHip
    10: 26,  # RKnee
    11: 28,  # RAnkle
    12: 23,  # LHip
    13: 25,  # LKnee
    14: 27,  # LAnkle
    15: 5,   # REye
    16: 2,   # LEye
    17: 8,   # REar
    18: 7,   # LEar
    19: 31,  # LBigToe
    20: -1,  # LSmallToe (approximate)
    21: 29,  # LHeel
    22: 32,  # RBigToe
    23: -1,  # RSmallToe (approximate)
    24: 30,  # RHeel
}

# OpenPose BODY_25 bone connections (parent, child)
OPENPOSE_BONES = [
    (1, 0), (1, 2), (1, 5),
    (2, 3), (3, 4),
    (5, 6), (6, 7),
    (1, 8),
    (8, 9), (9, 10), (10, 11),
    (8, 12), (12, 13), (13, 14),
    (0, 15), (15, 17),
    (0, 16), (16, 18),
    (14, 19), (19, 20), (14, 21),
    (11, 22), (22, 23), (11, 24),
]

# OpenPose hand bone connections (21 keypoints)
HAND_BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

# Colors for skeleton rendering (BGR for OpenCV)
COLOR_BODY = (255, 255, 255)    # white for body
COLOR_LH = (255, 100, 100)      # blue-ish for left hand
COLOR_RH = (100, 255, 100)      # green-ish for right hand
COLOR_JOINT = (0, 220, 255)     # gold for joints

CANVAS_W = 512
CANVAS_H = 768


def parse_frame_151(frame: np.ndarray) -> dict:
    """Parse 151-dim frame (33 body xy + 21 LH xy + 21 RH xy + counter)."""
    frame = np.asarray(frame).ravel()
    return {
        "body": frame[0:66].reshape(33, 2),      # 33 * 2
        "lh": frame[66:108].reshape(21, 2),       # 21 * 2
        "rh": frame[108:150].reshape(21, 2),      # 21 * 2
    }


def mediapipe_to_openpose(mp_kp: dict) -> dict:
    """Convert MediaPipe keypoints dict to OpenPose format."""
    body_mp = mp_kp["body"]  # (33, 2)
    lh_mp = mp_kp["lh"]      # (21, 2)
    rh_mp = mp_kp["rh"]      # (21, 2)

    # Map body: 33 → 25
    body_op = np.zeros((25, 2), dtype=np.float32)
    for op_idx, mp_idx in MEDIAPIPE_TO_OPENPOSE.items():
        if mp_idx >= 0 and mp_idx < 33:
            body_op[op_idx] = body_mp[mp_idx]

    # Compute Neck (midpoint of shoulders)
    body_op[1] = (body_mp[11] + body_mp[12]) / 2.0

    # Compute MidHip (midpoint of hips)
    body_op[8] = (body_mp[23] + body_mp[24]) / 2.0

    return {
        "body": body_op,   # (25, 2)
        "lh": lh_mp.copy(),   # (21, 2)
        "rh": rh_mp.copy(),   # (21, 2)
    }


def scale_keypoints(kp: dict, canvas_size: tuple) -> dict:
    """Scale and offset keypoints to fit canvas with margin."""
    cw, ch = canvas_size
    all_pts = np.vstack([kp["body"], kp["lh"], kp["rh"]])
    valid = np.all(np.isfinite(all_pts), axis=1)
    if not valid.any():
        return kp

    pts = all_pts[valid]
    x_min, y_min = pts[:, 0].min(), pts[:, 1].min()
    x_max, y_max = pts[:, 0].max(), pts[:, 1].max()

    # Compute scale factor with 15% margin
    w_range = x_max - x_min
    h_range = y_max - y_min
    if w_range < 1e-6 or h_range < 1e-6:
        return kp

    margin = 0.15
    scale_x = cw * (1 - 2 * margin) / w_range
    scale_y = ch * (1 - 2 * margin) / h_range
    scale = min(scale_x, scale_y)

    # Center the content
    x_offset = (cw - w_range * scale) / 2 - x_min * scale
    y_offset = (ch - h_range * scale) / 2 - y_min * scale

    def _transform(arr):
        result = arr.copy()
        result[:, 0] = result[:, 0] * scale + x_offset
        result[:, 1] = result[:, 1] * scale + y_offset
        return result

    return {
        "body": _transform(kp["body"]),
        "lh": _transform(kp["lh"]),
        "rh": _transform(kp["rh"]),
    }


def draw_bones(canvas, kp, bones, color, thickness=2):
    """Draw bone connections on canvas."""
    for i, j in bones:
        if i >= kp.shape[0] or j >= kp.shape[0]:
            continue
        x1, y1 = float(kp[i, 0]), float(kp[i, 1])
        x2, y2 = float(kp[j, 0]), float(kp[j, 1])
        if np.isfinite(x1) and np.isfinite(y1) and np.isfinite(x2) and np.isfinite(y2):
            cv2.line(canvas, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness, cv2.LINE_AA)


def draw_joints(canvas, kp, color, radius=3):
    """Draw joint points on canvas."""
    for i in range(kp.shape[0]):
        x, y = float(kp[i, 0]), float(kp[i, 1])
        if np.isfinite(x) and np.isfinite(y):
            cv2.circle(canvas, (int(x), int(y)), radius, color, -1, cv2.LINE_AA)


def render_openpose_frame(
    kp_op: dict,
    canvas_size: tuple = (CANVAS_W, CANVAS_H),
) -> np.ndarray:
    """Render a single frame as OpenPose-style skeleton image.

    Returns:
        np.ndarray: (H, W, 3) BGR image (OpenCV format) — will be converted to RGB for ControlNet.
    """
    cw, ch = canvas_size
    kp = scale_keypoints(kp_op, canvas_size)

    # Black background
    canvas = np.zeros((ch, cw, 3), dtype=np.uint8)

    # Draw bones
    draw_bones(canvas, kp["body"], OPENPOSE_BONES, COLOR_BODY, thickness=2)
    draw_bones(canvas, kp["lh"], HAND_BONES, COLOR_LH, thickness=2)
    draw_bones(canvas, kp["rh"], HAND_BONES, COLOR_RH, thickness=2)

    # Draw joints
    draw_joints(canvas, kp["body"], COLOR_JOINT, radius=3)
    draw_joints(canvas, kp["lh"], COLOR_LH, radius=2)
    draw_joints(canvas, kp["rh"], COLOR_RH, radius=2)

    return canvas


def poses_to_openpose_images(
    poses: np.ndarray,
    canvas_size: tuple = (CANVAS_W, CANVAS_H),
) -> list:
    """Convert a (T, 151) pose array to a list of OpenPose skeleton images (RGB)."""
    from PIL import Image
    images = []
    for t in range(poses.shape[0]):
        mp_kp = parse_frame_151(poses[t])
        op_kp = mediapipe_to_openpose(mp_kp)
        frame_bgr = render_openpose_frame(op_kp, canvas_size)
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        images.append(Image.fromarray(frame_rgb))
    return images
