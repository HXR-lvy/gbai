#!/usr/bin/env python3
"""Verify keypoint connections against Prompt2Sign skeletalModel and render a GIF.

Usage:
    python scripts/verify_keypoint_connections.py --index 0 --out outputs/verify_keypoints.gif
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.sign_data import _read_pose_line
from src.rendering.skeleton import (
    BODY_CONNECTIONS,
    HAND_CONNECTIONS,
    WRIST_HAND,
    render_skeleton_animation,
)


def _load_official_structure():
    tool_path = (
        Path(__file__).resolve().parent.parent
        / "Prompt2Sign"
        / "Prompt2Sign"
        / "tools"
        / "2D_to_3D"
        / "skeletalModel.py"
    )
    spec = importlib.util.spec_from_file_location("p2s_skeletal", tool_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.getSkeletalModelStructure()


def _official_connections(structure):
    body = []
    lh = []
    rh = []
    for a, b, _ in structure:
        if a < 8 and b < 8:
            body.append((a, b))
        elif 8 <= a <= 28 and 8 <= b <= 28:
            lh.append((a - 8, b - 8))
        elif 29 <= a <= 49 and 29 <= b <= 49:
            rh.append((a - 29, b - 29))
    return body, lh, rh


def parse_args():
    p = argparse.ArgumentParser(description="Verify skeleton connections and render sample")
    p.add_argument("--lang", default="asl", choices=["asl", "gsl"])
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--max_frames", type=int, default=180)
    p.add_argument("--out", type=Path, default=Path("outputs/verify_keypoints.gif"))
    return p.parse_args()


def main():
    args = parse_args()
    structure = _load_official_structure()
    official_body, official_lh, official_rh = _official_connections(structure)

    ok = True
    checks = [
        ("body", sorted(BODY_CONNECTIONS), sorted(official_body)),
        ("left hand", sorted(HAND_CONNECTIONS), sorted(official_lh)),
        ("right hand", sorted(HAND_CONNECTIONS), sorted(official_rh)),
    ]
    for name, current, official in checks:
        match = current == official
        ok = ok and match
        print(f"{name}: {'OK' if match else 'MISMATCH'} ({len(current)} edges)")
        if not match:
            print(f"  current  = {current}")
            print(f"  official = {official}")

    wrist_ok = all(
        (body_idx, hand_idx) in [(7, 0), (4, 0)]
        for body_idx, side, hand_idx in WRIST_HAND
    )
    ok = ok and wrist_ok
    print(f"wrist-hand mapping: {'OK' if wrist_ok else 'MISMATCH'}")
    if not ok:
        raise SystemExit(1)

    data_dir = Path("data") / args.lang
    text_path = data_dir / "train.text"
    skels_path = data_dir / "train.skels"
    text = ""
    pose = None
    with text_path.open("r", encoding="utf-8", errors="replace") as tf, \
         skels_path.open("r", encoding="utf-8", errors="replace") as sf:
        for i, (tline, sline) in enumerate(zip(tf, sf)):
            if i == args.index:
                text = tline.strip()
                pose = _read_pose_line(sline)
                break
    if pose is None:
        raise RuntimeError(f"No usable sample at index {args.index} in {args.lang} train set")
    if pose.shape[0] > args.max_frames:
        pose = pose[: args.max_frames]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    render_skeleton_animation(
        pose,
        args.out,
        fps=25,
        title=f"{args.lang.upper()} train #{args.index}: {text[:40]}",
    )
    print(f"GIF saved to {args.out} ({pose.shape[0]} frames)")
    print(f"text: {text}")


if __name__ == "__main__":
    main()
