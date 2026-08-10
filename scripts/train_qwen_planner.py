#!/usr/bin/env python3
"""LoRA SFT of Qwen3.5 as the coarse sign planner (Stage 2).

The planner outputs only semantic/kinematic plan tokens and a duration bucket.

Usage:
    python scripts/train_qwen_planner.py --config configs/qwen_slp_v2.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import Dataset

from src.models.planner_vocab import add_plan_tokens
from src.utils.helpers import load_config, set_seed


def parse_args():
    p = argparse.ArgumentParser(description="LoRA SFT Qwen3.5 sign planner")
    p.add_argument("--config", type=Path, default=Path("configs/qwen_slp_v2.yaml"))
    p.add_argument("--max_samples", type=int, default=0)
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


class PlannerDataset(Dataset):
    def __init__(self, jsonl_path: Path, tokenizer, max_length: int, max_samples: int = 0):
        self.records: List[dict] = []
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                self.records.append(json.loads(line))
                if max_samples and len(self.records) >= max_samples:
                    break
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = [self._build(rec) for rec in self.records]

    def _build(self, rec: dict) -> Dict[str, List[int]]:
        prompt = f"Translate to {rec['language']}: {rec['text']}\nPlan: "
        output = rec["tokens"]
        prompt_ids = self.tokenizer(
            prompt, add_special_tokens=True, truncation=True, max_length=self.max_length
        ).input_ids
        output_ids = self.tokenizer(
            output, add_special_tokens=False, truncation=True, max_length=self.max_length
        ).input_ids
        eos = [self.tokenizer.eos_token_id] if self.tokenizer.eos_token_id is not None else []
        input_ids = (prompt_ids + output_ids + eos)[: self.max_length]
        labels = [-100] * len(prompt_ids) + output_ids + eos
        labels = labels[: self.max_length]
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": [1] * len(input_ids),
        }

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


class PlannerCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features: Sequence[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        pad_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
        input_ids, labels, attention_mask = [], [], []
        for f in features:
            pad = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [pad_id] * pad)
            labels.append(f["labels"] + [-100] * pad)
            attention_mask.append(f["attention_mask"] + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


def main():
    args = parse_args()
    set_seed(args.seed)
    cfg = load_config(args.config)
    q_cfg = cfg["qwen"]
    tr_cfg = cfg.get("planner_training", {})
    data_cfg = cfg.get("data", {})
    st_cfg = cfg["hierarchical_tokenizer"]
    plan_dir = Path(data_cfg.get("planner_out_dir", "data/hierarchical_sft"))
    train_path = plan_dir / "train.jsonl"
    dev_path = plan_dir / "dev.jsonl"
    if not train_path.exists():
        raise FileNotFoundError(
            f"{train_path} not found. Run scripts/prepare_planner_tokens.py first."
        )

    try:
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
        from peft import LoraConfig, get_peft_model
    except ImportError as e:
        raise RuntimeError("Missing transformers/peft. Install project deps.") from e

    tokenizer = AutoTokenizer.from_pretrained(q_cfg["model_name"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    add_plan_tokens(
        tokenizer,
        st_cfg.get("semantic_codebook_size", 2048),
        st_cfg.get("kinematic_codebook_size", 2048),
        st_cfg.get("semantic_levels", 2),
        st_cfg.get("kinematic_levels", 2),
    )

    max_samples = args.max_samples or data_cfg.get("max_samples", 0)
    max_length = q_cfg.get("max_length", 1024)
    train_ds = PlannerDataset(train_path, tokenizer, max_length, max_samples)
    eval_ds = (
        PlannerDataset(dev_path, tokenizer, max_length, max_samples)
        if dev_path.exists()
        else None
    )

    torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        q_cfg["model_name"],
        torch_dtype=torch_dtype,
        device_map="auto",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.resize_token_embeddings(len(tokenizer))
    lora_cfg = LoraConfig(
        r=tr_cfg.get("lora_rank", 32),
        lora_alpha=tr_cfg.get("lora_alpha", 64),
        lora_dropout=tr_cfg.get("lora_dropout", 0.05),
        target_modules=tr_cfg.get(
            "target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
        modules_to_save=["embed_tokens"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    out_dir = args.out or Path(q_cfg.get("adapter_dir", "outputs/hierarchical_slp/planner_lora"))
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs = args.epochs or tr_cfg.get("epochs", 3)
    training_args = TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=tr_cfg.get("batch_size", 2),
        per_device_eval_batch_size=tr_cfg.get("eval_batch_size", 2),
        gradient_accumulation_steps=tr_cfg.get("gradient_accumulation_steps", 8),
        learning_rate=tr_cfg.get("lr", 2e-4),
        num_train_epochs=epochs,
        lr_scheduler_type="cosine",
        warmup_ratio=tr_cfg.get("warmup_ratio", 0.05),
        bf16=torch.cuda.is_available(),
        gradient_checkpointing=True,
        max_grad_norm=tr_cfg.get("grad_clip", 1.0),
        logging_steps=tr_cfg.get("logging_steps", 20),
        eval_strategy="steps",
        eval_steps=tr_cfg.get("eval_steps", 500),
        save_steps=tr_cfg.get("save_steps", 500),
        save_total_limit=tr_cfg.get("save_total_limit", 3),
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=["none"],
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=PlannerCollator(tokenizer),
    )
    trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    trainer.save_model(str(out_dir / "final"))
    tokenizer.save_pretrained(str(out_dir / "final"))
    print(f"Planner LoRA adapter saved to {out_dir / 'final'}")


if __name__ == "__main__":
    main()
