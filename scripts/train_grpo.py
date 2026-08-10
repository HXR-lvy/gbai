#!/usr/bin/env python3
"""Multi-objective GRPO alignment for Planner + Flow-DiT condition weights.

Usage:
    python scripts/train_grpo.py --config configs/qwen_slp_v2.yaml --mode synthetic
    python scripts/train_grpo.py --config configs/qwen_slp_v2.yaml --mode qwen
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.training.grpo import group_advantages, grpo_loss
from src.utils.helpers import load_config, set_seed


def parse_args():
    p = argparse.ArgumentParser(description="GRPO alignment for hierarchical SLP")
    p.add_argument("--config", type=Path, default=Path("configs/qwen_slp_v2.yaml"))
    p.add_argument("--mode", choices=["synthetic", "qwen"], default="synthetic")
    p.add_argument("--device", default="auto")
    p.add_argument("--group_size", type=int, default=0)
    p.add_argument("--max_steps", type=int, default=0)
    p.add_argument("--prompt", default="hello world")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


class SyntheticPolicy(nn.Module):
    def __init__(self, in_dim: int = 8, out_dim: int = 4):
        super().__init__()
        self.net = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return self.net(x)


def _run_synthetic(args, cfg):
    device = torch.device(
        args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    grpo_cfg = cfg.get("grpo", {})
    group_size = args.group_size or grpo_cfg.get("group_size", 8)
    max_steps = args.max_steps or grpo_cfg.get("max_steps", 1000)
    beta = grpo_cfg.get("beta", 0.04)
    policy = SyntheticPolicy().to(device)
    ref_policy = SyntheticPolicy().to(device)
    ref_policy.load_state_dict(policy.state_dict())
    optimizer = torch.optim.AdamW(policy.parameters(), lr=grpo_cfg.get("lr", 1e-5))
    for step in range(1, max_steps + 1):
        x = torch.randn(group_size, 8, device=device)
        logits = policy(x)
        with torch.no_grad():
            ref_logits = ref_policy(x)
        probs = F.softmax(logits, dim=-1)
        actions = torch.distributions.Categorical(probs).sample()
        logprobs = torch.log_softmax(logits, dim=-1).gather(1, actions.unsqueeze(1)).squeeze(1)
        ref_logprobs = torch.log_softmax(ref_logits, dim=-1).gather(1, actions.unsqueeze(1)).squeeze(1)
        rewards = probs.max(dim=-1).values * 0.5 + torch.rand(group_size, device=device) * 0.5
        adv = group_advantages(rewards.unsqueeze(0))
        loss = grpo_loss(
            logprobs.unsqueeze(0),
            ref_logprobs.unsqueeze(0),
            adv,
            beta=beta,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            print(f"step {step:05d} | grpo_loss={loss.item():.6f} | reward={rewards.mean().item():.4f}")
    print("Synthetic GRPO smoke test finished.")


def _run_qwen(args, cfg):
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
    except ImportError as e:
        raise RuntimeError("Missing transformers/peft. Install project deps.") from e

    from src.inference.hierarchical_pipeline import HierarchicalSignPipeline
    from src.models.planner_vocab import add_plan_tokens
    from src.training.rewards import compute_total_reward

    device = torch.device(
        args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    q_cfg = cfg["qwen"]
    st_cfg = cfg["hierarchical_tokenizer"]
    grpo_cfg = cfg.get("grpo", {})
    group_size = args.group_size or grpo_cfg.get("group_size", 8)
    max_steps = args.max_steps or grpo_cfg.get("max_steps", 1000)
    beta = grpo_cfg.get("beta", 0.04)
    adapter_dir = Path(q_cfg.get("adapter_dir", "outputs/hierarchical_slp/planner_lora/final"))
    if not adapter_dir.exists():
        raise FileNotFoundError(f"Planner adapter not found: {adapter_dir}")

    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    add_plan_tokens(
        tokenizer,
        st_cfg.get("semantic_codebook_size", 2048),
        st_cfg.get("kinematic_codebook_size", 2048),
        st_cfg.get("semantic_levels", 2),
        st_cfg.get("kinematic_levels", 2),
    )
    base = AutoModelForCausalLM.from_pretrained(
        q_cfg["model_name"],
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        device_map="auto",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    policy = PeftModel.from_pretrained(base, adapter_dir).to(device)
    policy.train()
    ref_model = PeftModel.from_pretrained(base, adapter_dir).to(device)
    ref_model.eval()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, policy.parameters()),
        lr=grpo_cfg.get("lr", 1e-5),
    )
    pipeline = HierarchicalSignPipeline(
        config_path=args.config,
        planner_adapter_dir=adapter_dir,
        device=str(device),
    )
    prompt = f"Translate to ASL: {args.prompt}\nPlan: "
    weights = grpo_cfg.get("reward", {"semantic": 0.4, "physical": 0.3, "hand": 0.3})

    for step in range(1, max_steps + 1):
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = policy.generate(
                **inputs,
                max_new_tokens=cfg["qwen"]["generation"].get("max_new_tokens", 512),
                do_sample=True,
                temperature=0.8,
                num_return_sequences=group_size,
                return_dict_in_generate=True,
                output_scores=True,
            )
        generated_ids = outputs.sequences[:, inputs["input_ids"].shape[1]:]
        rewards = []
        for i in range(group_size):
            text = tokenizer.decode(generated_ids[i], skip_special_tokens=False)
            pose = pipeline.plan_to_pose(text, language="ASL")
            r = compute_total_reward(args.prompt, pose, weights)
            rewards.append(r["total"])
        rewards_t = torch.tensor(rewards, device=device)
        adv = group_advantages(rewards_t.unsqueeze(0)).squeeze(0)
        # Token-level log-probs from generated scores.
        logprobs = []
        ref_logprobs = []
        seq_lens = []
        prompt_ids = inputs["input_ids"]
        prompt_len = int(prompt_ids.shape[1])
        for i in range(group_size):
            seq = generated_ids[i]
            seq_lens.append(int(seq.numel()))
            full = torch.cat([prompt_ids, seq.unsqueeze(0)], dim=1)
            with torch.no_grad():
                ref_logits = ref_model(input_ids=full).logits[0]
                ref_lp = torch.log_softmax(ref_logits, dim=-1)
                target_pos = torch.arange(
                    prompt_len, prompt_len + int(seq.numel()), device=device
                )
                ref_lp = ref_lp[target_pos - 1].gather(1, seq.unsqueeze(1)).squeeze(1)
            step_scores = []
            for pos in range(int(seq.numel())):
                step_scores.append(outputs.scores[pos][i])
            logits = torch.stack(step_scores, dim=0)
            lp = torch.log_softmax(logits, dim=-1).gather(1, seq.unsqueeze(1)).squeeze(1)
            logprobs.append(lp)
            ref_logprobs.append(ref_lp)
        max_len = max(seq_lens)
        lp_pad, ref_pad, mask = [], [], []
        for i in range(group_size):
            lp = logprobs[i]
            rlp = ref_logprobs[i]
            pad = max_len - len(lp)
            lp_pad.append(F.pad(lp, (0, pad), value=0.0))
            ref_pad.append(F.pad(rlp, (0, pad), value=0.0))
            mask.append([1] * len(lp) + [0] * pad)
        logprobs_t = torch.stack(lp_pad)
        ref_logprobs_t = torch.stack(ref_pad)
        mask_t = torch.tensor(mask, dtype=torch.bool, device=device)
        loss = grpo_loss(
            logprobs_t,
            ref_logprobs_t,
            adv.unsqueeze(1).expand(-1, max_len),
            mask_t,
            beta=beta,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), grpo_cfg.get("grad_clip", 1.0))
        optimizer.step()
        if step % 10 == 0:
            print(f"step {step:05d} | grpo_loss={loss.item():.6f} | reward={rewards_t.mean().item():.4f}")
    policy.save_pretrained(str(adapter_dir / "grpo_final"))
    print(f"GRPO adapter saved to {adapter_dir / 'grpo_final'}")


def main():
    args = parse_args()
    set_seed(args.seed)
    cfg = load_config(args.config)
    if args.mode == "synthetic":
        _run_synthetic(args, cfg)
    else:
        _run_qwen(args, cfg)


if __name__ == "__main__":
    main()
