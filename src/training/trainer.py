"""Training loop for diffusion-based sign language pose generation."""

from __future__ import annotations

import json
import time
import contextlib
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import yaml

from src.data.dataset import SignLanguageDataset
from src.models.text_encoder import MultilingualTextEncoder
from src.models.diffusion import GaussianDiffusion
from src.training.losses import build_pose_weights, motion_smoothness_loss


class DiffusionTrainer:
    """Trains the diffusion model with optional VLM evaluation."""

    def __init__(
        self,
        config: Dict[str, Any],
        diffusion: GaussianDiffusion,
        text_encoder: MultilingualTextEncoder,
        train_loaders: Dict[str, DataLoader],
        dev_datasets: Dict[str, SignLanguageDataset],
        device: torch.device,
    ):
        self.cfg = config
        self.diffusion = diffusion
        self.text_encoder = text_encoder
        self.train_loaders = train_loaders
        self.dev_datasets = dev_datasets
        self.device = device

        # Optimizer
        trainable = [p for p in diffusion.parameters() if p.requires_grad]
        trainable += [p for p in text_encoder.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            trainable,
            lr=config["training"]["lr"],
            weight_decay=config["training"]["weight_decay"],
        )

        self.use_amp = device.type == "cuda"
        if self.use_amp:
            self.scaler = torch.amp.GradScaler(device.type)
        else:
            self.scaler = None

        self.pose_weights = build_pose_weights(
            config["model"]["pose_dim"],
            config["training"]["hand_weight"]
        ).to(device)

        self.output_dir = Path(config.get("output_dir", "outputs"))
        self.checkpoint_dir = Path(config.get("checkpoint_dir", "outputs/checkpoints"))
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.current_epoch = 0
        self.best_vlm_score = -float("inf")
        self.best_dev_loss = float("inf")
        self.train_losses: List[float] = []
        self.dev_losses: List[float] = []

        # VLM evaluator (lazy init)
        self.vlm_evaluator = None

    def _init_vlm(self):
        if self.vlm_evaluator is not None:
            return
        vlm_cfg = self.cfg.get("vlm", {})
        backend = vlm_cfg.get("backend", "api")
        if backend == "local":
            from src.evaluation.vlm_local import LocalVLMEvaluator
            local_cfg = vlm_cfg.get("local", {})
            model_name = local_cfg.get("model_name", "auto")
            if model_name == "auto":
                model_name = None  # let evaluator auto-select
            self.vlm_evaluator = LocalVLMEvaluator(model_name=model_name)
        elif backend == "api":
            from src.evaluation.vlm_api import APIVLMEvaluator
            api_cfg = vlm_cfg.get("api", {})
            self.vlm_evaluator = APIVLMEvaluator(
                provider=api_cfg.get("provider", "openai"),
                model=api_cfg.get("model", "gpt-4o"),
            )

    def _encode_texts(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        token_embeds, attn_mask = self.text_encoder.encode(texts, return_tensors=True)
        return {"token_embeds": token_embeds, "attention_mask": attn_mask}

    def train_epoch(self) -> float:
        self.diffusion.train()
        self.text_encoder.train()
        total_loss = 0.0
        total_batches = 0

        languages = list(self.train_loaders.keys())
        loaders = {lang: iter(self.train_loaders[lang]) for lang in languages}
        max_batches = max(len(dl) for dl in self.train_loaders.values())

        for _ in range(max_batches):
            for lang in languages:
                try:
                    batch = next(loaders[lang])
                except StopIteration:
                    loaders[lang] = iter(self.train_loaders[lang])
                    batch = next(loaders[lang])

                loss = self._train_step(batch)
                total_loss += loss
                total_batches += 1

        return total_loss / max(total_batches, 1)

    def _train_step(self, batch: Dict) -> float:
        texts = batch["texts"]
        poses = batch["pose"].to(self.device)
        pose_mask = batch["pose_mask"].to(self.device)

        enc = self._encode_texts(texts)
        text_emb = enc["token_embeds"].to(self.device)
        text_mask = enc["attention_mask"].to(self.device).bool()

        self.optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(self.device.type) if self.use_amp else contextlib.nullcontext():
            loss = self.diffusion.compute_loss(
                poses, text_emb, pose_mask, text_mask,
                pose_weights=self.pose_weights,
                text_drop_prob=self.cfg["training"].get("text_drop_prob", 0.1),
                motion_weight=self.cfg["training"].get("motion_weight", 0.0),
            )

        if self.use_amp and self.scaler is not None:
            self.scaler.scale(loss).backward()
            grad_clip = self.cfg["training"].get("grad_clip", 1.0)
            if grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.diffusion.parameters(), grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            grad_clip = self.cfg["training"].get("grad_clip", 1.0)
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.diffusion.parameters(), grad_clip)
            self.optimizer.step()

        return loss.item()

    @torch.no_grad()
    def evaluate(self) -> float:
        self.diffusion.eval()
        self.text_encoder.eval()
        total_loss = 0.0
        total_batches = 0

        for lang, loader in self.train_loaders.items():
            for batch in loader:
                texts = batch["texts"]
                poses = batch["pose"].to(self.device)
                enc = self._encode_texts(texts)
                text_emb = enc["token_embeds"].to(self.device)
                text_mask = enc["attention_mask"].to(self.device).bool()
                loss = self.diffusion.compute_loss(
                    poses, text_emb, pose_weights=self.pose_weights,
                    text_drop_prob=0.0,
                )
                total_loss += loss.item()
                total_batches += 1
            break

        return total_loss / max(total_batches, 1)

    def train(self, epochs: int, vlm_eval_freq: int = 5, vlm_eval_samples: int = 20):
        print(f"\n{'='*60}")
        print(f"Starting training for {epochs} epochs")
        print(f"Device: {self.device}")
        params = sum(p.numel() for p in self.diffusion.parameters())
        print(f"Total params: {params:,}")
        print(f"AMP enabled: {self.use_amp}")
        print(f"{'='*60}\n")

        for epoch in range(1, epochs + 1):
            self.current_epoch = epoch
            t0 = time.time()

            train_loss = self.train_epoch()
            dev_loss = self.evaluate()

            self.train_losses.append(train_loss)
            self.dev_losses.append(dev_loss)

            elapsed = time.time() - t0
            gpu_mem = ""
            if self.device.type == "cuda":
                mem = torch.cuda.max_memory_allocated() / 1024**3
                gpu_mem = f" | GPU mem: {mem:.1f}GB"
            print(f"Epoch {epoch:3d}/{epochs} | train_loss={train_loss:.6f} | "
                  f"dev_loss={dev_loss:.6f} | time={elapsed:.1f}s{gpu_mem}")

            if dev_loss < self.best_dev_loss:
                self.best_dev_loss = dev_loss
                self.save_checkpoint("best_dev.pt")

            if epoch % vlm_eval_freq == 0 or epoch == 1:
                try:
                    self._init_vlm()
                    if self.vlm_evaluator is not None:
                        vlm_score = self._run_vlm_eval(vlm_eval_samples)
                        print(f"  VLM avg score: {vlm_score:.3f}")
                        if vlm_score > self.best_vlm_score:
                            self.best_vlm_score = vlm_score
                            self.save_checkpoint("best_vlm.pt")
                except Exception as e:
                    print(f"  VLM eval skipped: {e}")

            if epoch % 10 == 0:
                self.save_checkpoint(f"epoch_{epoch:03d}.pt")

            self.save_checkpoint("latest.pt")

        print(f"\nTraining complete. Best dev loss: {self.best_dev_loss:.6f}")

    def _run_vlm_eval(self, num_samples: int) -> float:
        if self.vlm_evaluator is None:
            return -1.0
        torch.cuda.empty_cache()  # free GPU memory before loading VLM

        scores = []
        for lang, ds in self.dev_datasets.items():
            indices = torch.randperm(len(ds))[:min(num_samples, len(ds))]
            for idx in indices:
                text, pose_gt, language = ds[idx]
                enc = self._encode_texts([text])
                text_emb = enc["token_embeds"].to(self.device)
                text_mask = enc["attention_mask"].to(self.device).bool()
                gen_frames = min(self.cfg["inference"]["max_frames"], pose_gt.shape[0])
                pred = self.diffusion.ddim_sample(
                    text_emb, text_mask, num_frames=gen_frames,
                    sampling_steps=self.cfg["diffusion"]["sampling_steps"],
                )
                pred_np = pred[0].cpu().numpy()
                pred_np = self._trim_frames(pred_np)
                if pred_np.shape[0] < 2:
                    scores.append(0.0)
                    continue

                try:
                    score = self.vlm_evaluator.evaluate(pred_np, text, language)
                    scores.append(score)
                except Exception:
                    scores.append(0.0)

        avg = sum(scores) / max(len(scores), 1)
        if self.vlm_evaluator is not None and hasattr(self.vlm_evaluator, "finish"):
            self.vlm_evaluator.finish()
        torch.cuda.empty_cache()  # free VLM memory for training
        return avg

    def _trim_frames(self, pose: "np.ndarray", threshold: float = 0.001) -> "np.ndarray":
        import numpy as np
        if pose.shape[0] < 3:
            return pose
        motion = np.abs(pose[1:, :150] - pose[:-1, :150]).mean(axis=1)
        active = motion > threshold
        if not active.any():
            return pose[:2]
        last_active = np.where(active)[0][-1] + 2
        return pose[:last_active]

    def save_checkpoint(self, filename: str) -> None:
        path = self.checkpoint_dir / filename
        # Collect per-language norm stats from datasets
        norm_stats = {}
        for lang, ds in self.dev_datasets.items():
            norm_stats[lang] = {"y_mean": ds.y_mean.tolist(), "y_std": ds.y_std.tolist()}
        state = {
            "epoch": self.current_epoch,
            "diffusion_state": self.diffusion.state_dict(),
            "text_encoder_state": self.text_encoder.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "best_dev_loss": self.best_dev_loss,
            "best_vlm_score": self.best_vlm_score,
            "train_losses": self.train_losses,
            "dev_losses": self.dev_losses,
            "config": self.cfg,
            "norm_stats": norm_stats,
        }
        if self.scaler is not None:
            state["scaler_state"] = self.scaler.state_dict()
        torch.save(state, path)
        print(f"  Checkpoint saved: {path}")
