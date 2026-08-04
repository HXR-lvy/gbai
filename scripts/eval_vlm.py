#!/usr/bin/env python3
"""Batch VLM evaluation script.

Usage:
    python scripts/eval_vlm.py --ckpt outputs/checkpoints/best_vlm.pt --num_samples 30
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from src.inference.pipeline import SignLanguagePipeline


def parse_args():
    p = argparse.ArgumentParser(description="VLM evaluation of sign language model")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--num_samples", type=int, default=20)
    p.add_argument("--device", default="auto")
    p.add_argument("--vlm_backend", default="api", choices=["api", "local"])
    p.add_argument("--output", type=Path, default=Path("outputs/vlm_eval_results.json"))
    return p.parse_args()


def main():
    args = parse_args()

    pipeline = SignLanguagePipeline(
        checkpoint_path=args.ckpt,
        config_path=args.config,
        device=args.device,
    )

    # Init VLM evaluator
    if args.vlm_backend == "local":
        from src.evaluation.vlm_local import LocalVLMEvaluator
        evaluator = LocalVLMEvaluator()
    else:
        from src.evaluation.vlm_api import APIVLMEvaluator
        evaluator = APIVLMEvaluator()

    # Load dev data
    from src.data.dataset import build_datasets
    dev_ds = build_datasets(pipeline.cfg["languages"], "dev", 0)

    results = []
    for lang, ds in dev_ds.items():
        lang_cfg = pipeline.cfg["languages"][lang]
        indices = np.random.choice(len(ds), min(args.num_samples, len(ds)), replace=False)

        for idx in indices:
            text, pose_gt, language = ds[idx]

            # Generate
            pose_pred, _ = pipeline.generate(text, language=language)

            # VLM evaluation
            try:
                score = evaluator.evaluate(pose_pred, text, language)
            except Exception as e:
                print(f"  Error evaluating: {e}")
                score = 0.0

            results.append({
                "language": language,
                "text": text,
                "gt_frames": int(pose_gt.shape[0]),
                "pred_frames": int(pose_pred.shape[0]),
                "vlm_score": float(score),
            })
            print(f"  [{language}] score={score:.2f} | text: {text[:60]}...")

    # Compute summary
    avg_score = np.mean([r["vlm_score"] for r in results]) if results else 0.0
    summary = {
        "num_samples": len(results),
        "average_score": float(avg_score),
        "per_language": {},
        "details": results,
    }

    for r in results:
        lang = r["language"]
        if lang not in summary["per_language"]:
            summary["per_language"][lang] = {"scores": [], "count": 0}
        summary["per_language"][lang]["scores"].append(r["vlm_score"])
        summary["per_language"][lang]["count"] += 1

    for lang in summary["per_language"]:
        scores = summary["per_language"][lang]["scores"]
        summary["per_language"][lang]["avg_score"] = float(np.mean(scores))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to {args.output}")
    print(f"Overall VLM average: {avg_score:.3f}")


if __name__ == "__main__":
    main()
