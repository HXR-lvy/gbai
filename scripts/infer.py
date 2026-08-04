#!/usr/bin/env python3
"""Inference: text -> sign language skeleton animation.

Usage:
    python scripts/infer.py --text "hello world" --lang ASL --ckpt outputs/checkpoints/best_dev.pt
    python scripts/infer.py --text "guten tag" --lang GSL --ckpt outputs/checkpoints/best_dev.pt --out demo.gif
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inference.pipeline import SignLanguagePipeline


def parse_args():
    p = argparse.ArgumentParser(description="Sign language inference")
    p.add_argument("--text", required=True, help="Input text to sign")
    p.add_argument("--lang", default="ASL", help="Sign language (ASL, GSL)")
    p.add_argument("--ckpt", type=Path, required=True, help="Path to checkpoint.pt")
    p.add_argument("--config", type=Path, default=None, help="Optional config override")
    p.add_argument("--out", type=Path, default=None, help="Output animation path (.gif)")
    p.add_argument("--device", default="auto")
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--frames", type=int, default=0, help="Num frames to generate (0=auto)")
    p.add_argument("--steps", type=int, default=0, help="DDIM sampling steps (0=auto)")
    p.add_argument("--save_pose", type=Path, default=None, help="Save raw pose .npy")
    return p.parse_args()


def main():
    args = parse_args()

    pipeline = SignLanguagePipeline(
        checkpoint_path=args.ckpt,
        config_path=args.config,
        device=args.device,
    )

    kwargs = {}
    if args.frames > 0:
        kwargs["num_frames"] = args.frames
    if args.steps > 0:
        kwargs["sampling_steps"] = args.steps

    # Save raw pose if requested
    if args.save_pose:
        import numpy as np
        pose, counters = pipeline.generate(args.text, language=args.lang, **kwargs)
        args.save_pose.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_pose, pose.astype(np.float32))
        print(f"Pose saved to {args.save_pose}")
        print(f"Generated {pose.shape[0]} frames")

    # Render animation
    out_path = args.out or Path(f"outputs/{args.lang.lower()}_demo.gif")
    result = pipeline.generate_video(
        text=args.text,
        output_path=out_path,
        language=args.lang,
        fps=args.fps,
        **kwargs,
    )
    print(f"Animation saved to {result}")


if __name__ == "__main__":
    main()
