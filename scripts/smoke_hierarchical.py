#!/usr/bin/env python3
"""Smoke test for the finalized hierarchical SLP modules.

Usage:
    python scripts/smoke_hierarchical.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.models.flow_dit import FlowDiT, flow_matching_loss, sample_flow_matching
from src.models.hierarchical_tokenizer import HierarchicalSignTokenizer
from src.models.mano_refiner import MANOIKRefiner
from src.models.planner_vocab import format_plan_tokens, parse_plan_output
from src.training.grpo import group_advantages, grpo_loss


def main():
    torch.manual_seed(42)
    device = torch.device("cpu")
    pose = torch.randn(2, 64, 150, device=device) * 0.5
    mask = torch.ones(2, 64, dtype=torch.bool, device=device)

    tokenizer = HierarchicalSignTokenizer(
        pose_dim=150,
        code_dim=32,
        hidden=64,
        semantic_codebook_size=64,
        kinematic_codebook_size=64,
        articulatory_codebook_size=64,
        semantic_levels=2,
        kinematic_levels=2,
        articulatory_levels=1,
    ).to(device)
    rec, ids, loss = tokenizer(pose, mask)
    assert rec.shape == pose.shape and torch.isfinite(loss)
    encoded = tokenizer.encode(pose)
    decoded = tokenizer.decode(encoded, num_frames=64)
    assert decoded.shape == pose.shape
    print(f"tokenizer ok: loss={loss.item():.4f}")

    plan_ids = {
        part: {
            "semantic": ids[part]["semantic"],
            "kinematic": ids[part]["kinematic"],
        }
        for part in ["body", "lh", "rh"]
    }
    flow = FlowDiT(
        pose_dim=150,
        d_model=64,
        n_heads=4,
        n_layers=2,
        cond_dim=64,
        semantic_size=64,
        kinematic_size=64,
        semantic_levels=2,
        kinematic_levels=2,
    ).to(device)
    cond = flow.condition_encoder(plan_ids, ["ASL", "GSL"])
    losses = flow_matching_loss(flow, pose, cond)
    assert torch.isfinite(losses["total"])
    sampled = sample_flow_matching(flow, cond[:1], 64, steps=4)
    assert sampled.shape == (1, 64, 150)
    print(f"flow-dit ok: loss={losses['total'].item():.4f}")

    refiner = MANOIKRefiner(iterations=2)
    refined = refiner(pose)
    assert refined.shape == pose.shape and torch.isfinite(refined).all()
    print("mano-ik refiner ok")

    formatted = format_plan_tokens(
        {
            part: {
                "semantic": [[0, 1], [2, 3]],
                "kinematic": [[4], [5]],
            }
            for part in ["body", "lh", "rh"]
        },
        semantic_size=64,
        kinematic_size=64,
        semantic_levels=2,
        kinematic_levels=2,
        language="ASL",
        num_frames=128,
    )
    parsed = parse_plan_output(formatted, 64, 64, 2, 2)
    assert len(parsed["body"]["semantic"][0]) == 2
    print("planner vocab ok")

    rewards = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    adv = group_advantages(rewards)
    lp = torch.randn(1, 4, 4).log_softmax(dim=-1)
    rlp = torch.randn(1, 4, 4).log_softmax(dim=-1)
    loss = grpo_loss(
        lp,
        rlp,
        adv.unsqueeze(-1).expand(-1, 4, 4),
        torch.ones(1, 4, dtype=torch.bool),
    )
    assert torch.isfinite(loss)
    print("grpo components ok")
    print("All hierarchical smoke tests passed.")


if __name__ == "__main__":
    main()
