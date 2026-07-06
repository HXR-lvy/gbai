#!/usr/bin/env python3
"""Pose-to-Video: Convert predicted skeleton sequence to sign language video.

Pipeline:
  1. Load pred.npy (T, 151) skeleton
  2. Convert to OpenPose 25-body + hands skeleton images
  3. ControlNet + AnimateDiff → video

Usage:
    python scripts/pose_to_video.py \
      --pose outputs/signllm/pred.npy \
      --ref reference.png \
      --out outputs/sign_video.mp4 \
      --fps 25
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from mediapipe_to_openpose import poses_to_openpose_images
from pipeline_animate import IdentityPosePipeline


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate sign language video from skeleton predictions.")
    p.add_argument("--pose", type=Path, required=True, help="Path to pred.npy (T, 151) skeleton array")
    p.add_argument("--ref", type=Path, required=True, help="Reference image for identity consistency")
    p.add_argument("--out", type=Path, default=Path("outputs/sign_video.mp4"), help="Output video path")
    p.add_argument("--prompt", default="", help="Custom text prompt for generation")
    p.add_argument("--negative_prompt", default="", help="Negative prompt")
    p.add_argument("--steps", type=int, default=25, help="Diffusion inference steps")
    p.add_argument("--guidance", type=float, default=7.5, help="Guidance scale")
    p.add_argument("--control_scale", type=float, default=0.85, help="ControlNet conditioning strength")
    p.add_argument("--chunk_size", type=int, default=16, help="Max frames per generation chunk")
    p.add_argument("--fps", type=int, default=25, help="Output video FPS")
    p.add_argument("--device", default="cuda", help="Device for inference")
    return p.parse_args()


def load_poses(path: Path) -> np.ndarray:
    """Load and validate pose array."""
    poses = np.load(str(path)).astype(np.float32)
    if poses.ndim != 2:
        poses = poses.reshape(poses.shape[0], -1)
    if poses.shape[1] != 151:
        print(f"Warning: expected frame_dim=151, got {poses.shape[1]}")
    print(f"Loaded {poses.shape[0]} frames, frame_dim={poses.shape[1]}")
    return poses


def main() -> None:
    args = parse_args()

    # Step 1: Load poses
    poses = load_poses(args.pose)

    # Step 2: Convert to OpenPose skeleton images
    print("Converting poses to OpenPose skeleton images...")
    skeleton_images = poses_to_openpose_images(poses, canvas_size=(512, 768))
    print(f"Generated {len(skeleton_images)} skeleton frames")

    # Read metadata if available
    meta_path = args.pose.parent / "metadata.txt"
    if meta_path.exists():
        with open(meta_path, "r") as f:
            print(f"Metadata: {f.read().strip()}")

    # Step 3: Build prompt
    prompt = args.prompt or (
        "a person performing sign language, upper body portrait, "
        "clear hand gestures, high quality, sharp focus, "
        "professional lighting, neutral background, realistic"
    )

    # Step 4: Generate video
    print(f"Generating video ({len(skeleton_images)} frames, chunk_size={args.chunk_size})...")
    pipeline = IdentityPosePipeline(device=args.device)

    pipeline.generate(
        skeleton_images=skeleton_images,
        ref_image=args.ref,
        output_path=args.out,
        prompt=prompt,
        negative_prompt=args.negative_prompt,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        controlnet_scale=args.control_scale,
        ip_adapter_scale=args.ip_scale,
        fps=args.fps,
    )

    print(f"Done! Video saved to {args.out}")


if __name__ == "__main__":
    main()
