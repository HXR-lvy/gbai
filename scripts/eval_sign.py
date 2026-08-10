#!/usr/bin/env python3
"""Evaluate Qwen3.5 or diffusion sign generation against acceptance metrics.

Usage:
    python scripts/eval_sign.py --kind qwen --config configs/qwen_slp.yaml
    python scripts/eval_sign.py --kind diffusion --ckpt outputs/cloud/checkpoints/best_vlm.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.data.sign_data import load_sign_sequences
from src.evaluation.sign_metrics import (
    summarize_generation,
    text_conditioning_distance,
)
from src.training.rewards import bone_length_variance, hand_reward, jerk_score
from src.utils.helpers import load_config


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate sign generation")
    p.add_argument("--kind", choices=["qwen", "diffusion", "hierarchical"], default="qwen")
    p.add_argument("--config", type=Path, default=Path("configs/qwen_slp.yaml"))
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--adapter", type=Path, default=None)
    p.add_argument("--num_samples", type=int, default=100)
    p.add_argument("--num_text_pairs", type=int, default=6)
    p.add_argument("--vlm", action="store_true")
    p.add_argument("--output", type=Path, default=Path("outputs/qwen_slp/eval.json"))
    p.add_argument("--device", default="auto")
    return p.parse_args()


def _load_model(args):
    cfg = load_config(args.config)
    if args.kind == "qwen":
        from src.inference.qwen_pipeline import SignQwenPipeline
        return SignQwenPipeline(
            config_path=args.config,
            adapter_dir=args.adapter,
            device=args.device,
        )
    if args.kind == "hierarchical":
        from src.inference.hierarchical_pipeline import HierarchicalSignPipeline
        return HierarchicalSignPipeline(
            config_path=args.config,
            planner_adapter_dir=args.adapter,
            device=args.device,
        )
    if not args.ckpt:
        raise SystemExit("--ckpt required for diffusion evaluation")
    from src.inference.pipeline import SignLanguagePipeline
    return SignLanguagePipeline(
        checkpoint_path=args.ckpt,
        config_path=args.config,
        device=args.device,
    )


def main():
    args = parse_args()
    cfg = load_config(args.config)
    model = _load_model(args)
    dev_seq = load_sign_sequences(cfg["languages"], "dev", max_samples=args.num_samples)

    evaluator = None
    if args.vlm:
        from src.evaluation.vlm_local import LocalVLMEvaluator
        evaluator = LocalVLMEvaluator()

    results = []
    conditioning = {}
    for lang, records in dev_seq.items():
        texts_for_conditioning = [r[0] for r in records[: args.num_text_pairs]]
        generated_pairs = []
        for text in texts_for_conditioning:
            pose, _ = model.generate(text, language=cfg["languages"][lang]["iso_code"])
            generated_pairs.append(pose)
        conditioning[lang] = text_conditioning_distance(generated_pairs)

        for text, gt in records:
            try:
                pred, _ = model.generate(
                    text, language=cfg["languages"][lang]["iso_code"]
                )
            except Exception as e:
                print(f"  [{lang}] generate failed: {e}")
                continue
            vlm_score = 0.0
            if evaluator is not None:
                try:
                    vlm_score = evaluator.evaluate(
                        pred, text, cfg["languages"][lang]["iso_code"]
                    )
                except Exception as e:
                    print(f"  VLM error: {e}")
            summary = summarize_generation(pred, gt, vlm_score=vlm_score)
            summary.update(
                {
                    "language": lang,
                    "text": text,
                    "bone_variance": bone_length_variance(pred),
                    "jerk": jerk_score(pred),
                    "hand_reward": hand_reward(pred),
                }
            )
            results.append(summary)
            print(
                f"[{lang}] vlm={vlm_score:.2f} motion={summary['pred_motion']:.4f} "
                f"jitter={summary['pred_jitter']:.4f} hand_var={summary['lh_variance']:.4f}/{summary['rh_variance']:.4f}"
            )

    if evaluator is not None:
        evaluator._unload()
    output = {
        "kind": args.kind,
        "num_samples": len(results),
        "text_conditioning_distance": conditioning,
        "average_vlm": float(np.mean([r["vlm_score"] for r in results])) if results else 0.0,
        "details": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
