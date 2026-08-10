#!/usr/bin/env python3
"""Encode normalized skeletons into coarse Qwen planner SFT jsonl files.

Usage:
    python scripts/prepare_planner_tokens.py --config configs/qwen_slp_v2.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.data.sign_data import load_sign_sequences, normalize_pose
from src.models.hierarchical_tokenizer import HierarchicalSignTokenizer
from src.models.planner_vocab import format_plan_tokens
from src.utils.helpers import load_config


def parse_args():
    p = argparse.ArgumentParser(description="Encode signs into planner SFT jsonl")
    p.add_argument("--config", type=Path, default=Path("configs/qwen_slp_v2.yaml"))
    p.add_argument("--device", default="auto")
    p.add_argument("--max_samples", type=int, default=0)
    p.add_argument("--out_dir", type=Path, default=None)
    return p.parse_args()


def _write_split(
    records,
    tokenizer: HierarchicalSignTokenizer,
    stats,
    language_cfgs,
    st_cfg,
    out_path: Path,
    split: str,
    device,
    max_samples: int,
):
    count = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    semantic_levels = st_cfg.get("semantic_levels", 2)
    kinematic_levels = st_cfg.get("kinematic_levels", 2)
    semantic_size = st_cfg.get("semantic_codebook_size", 2048)
    kinematic_size = st_cfg.get("kinematic_codebook_size", 2048)
    with out_path.open("w", encoding="utf-8") as f:
        for lang, items in records.items():
            for text, raw_pose in items:
                if max_samples and count >= max_samples:
                    break
                norm = normalize_pose(raw_pose, stats, lang)
                pose_t = torch.from_numpy(norm).unsqueeze(0).to(device)
                ids = tokenizer.encode(pose_t)
                plan_ids = {}
                for part in ["body", "lh", "rh"]:
                    plan_ids[part] = {}
                    for stage, levels in [
                        ("semantic", semantic_levels),
                        ("kinematic", kinematic_levels),
                    ]:
                        stage_ids = ids[part][stage][0]  # (levels, N)
                        plan_ids[part][stage] = [
                            stage_ids[level].tolist() for level in range(levels)
                        ]
                tokens = format_plan_tokens(
                    plan_ids,
                    semantic_size,
                    kinematic_size,
                    semantic_levels,
                    kinematic_levels,
                    language=language_cfgs[lang]["iso_code"],
                    num_frames=int(raw_pose.shape[0]),
                )
                f.write(
                    json.dumps(
                        {
                            "text": text,
                            "language": language_cfgs[lang]["iso_code"],
                            "frames": int(raw_pose.shape[0]),
                            "tokens": tokens,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                count += 1
    print(f"[{split}] wrote {count} samples to {out_path}")


def main():
    args = parse_args()
    cfg = load_config(args.config)
    st_cfg = cfg["hierarchical_tokenizer"]
    ckpt_path = Path(st_cfg["checkpoint"])
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Tokenizer checkpoint not found: {ckpt_path}. "
            "Run scripts/train_hierarchical_tokenizer.py first."
        )
    device = torch.device(
        args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    tokenizer = HierarchicalSignTokenizer.from_checkpoint(ckpt_path, device=str(device)).to(device)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    stats = ckpt["stats"]
    out_dir = args.out_dir or Path(cfg.get("data", {}).get("planner_out_dir", "data/hierarchical_sft"))
    max_samples = args.max_samples or cfg.get("data", {}).get("max_samples", 0)
    language_cfgs = cfg["languages"]
    min_motion = {
        lang: lcfg.get("min_motion", 0.0) for lang, lcfg in language_cfgs.items()
    }
    train_seq = load_sign_sequences(
        language_cfgs, "train", max_samples=max_samples, min_motion=min_motion
    )
    dev_seq = load_sign_sequences(language_cfgs, "dev", max_samples=max_samples)
    _write_split(
        train_seq,
        tokenizer,
        stats,
        language_cfgs,
        st_cfg,
        out_dir / "train.jsonl",
        "train",
        device,
        max_samples,
    )
    _write_split(
        dev_seq,
        tokenizer,
        stats,
        language_cfgs,
        st_cfg,
        out_dir / "dev.jsonl",
        "dev",
        device,
        max_samples,
    )


if __name__ == "__main__":
    main()
