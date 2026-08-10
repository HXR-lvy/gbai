#!/usr/bin/env python3
"""Inference for the finalized Hierarchical Sign-Flow architecture.

Usage:
    python scripts/infer_hierarchical_slp.py --text "hello world" --lang ASL \
        --config configs/qwen_slp_v2.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inference.hierarchical_pipeline import HierarchicalSignPipeline


def parse_args():
    p = argparse.ArgumentParser(description="Hierarchical sign inference")
    p.add_argument("--text", required=True)
    p.add_argument("--lang", default="ASL", choices=["ASL", "GSL"])
    p.add_argument("--config", type=Path, default=Path("configs/qwen_slp_v2.yaml"))
    p.add_argument("--adapter", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--frames", type=int, default=0)
    p.add_argument("--save_pose", type=Path, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    pipeline = HierarchicalSignPipeline(
        config_path=args.config,
        planner_adapter_dir=args.adapter,
        device=args.device,
    )
    kwargs = {}
    if args.frames > 0:
        kwargs["num_frames"] = args.frames
    if args.save_pose:
        import numpy as np

        pose, _ = pipeline.generate(args.text, language=args.lang, **kwargs)
        args.save_pose.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_pose, pose.astype(np.float32))
        print(f"Pose saved to {args.save_pose} ({pose.shape[0]} frames)")
    out_path = args.out or Path(f"outputs/hierarchical_{args.lang.lower()}_demo.gif")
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
