"""Inference pipeline for Qwen3.5 discrete sign token generation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from src.data.sign_data import denormalize_pose
from src.models.sign_tokenizer import SignTokenizer
from src.models.sign_vocab import add_sign_tokens, parse_sign_output
from src.utils.helpers import load_config


class SignQwenPipeline:
    def __init__(
        self,
        config_path: str | Path,
        adapter_dir: Optional[str | Path] = None,
        device: Optional[str] = None,
    ):
        self.cfg = load_config(config_path)
        q_cfg = self.cfg["qwen"]
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.adapter_dir = Path(adapter_dir or q_cfg.get("adapter_dir", "outputs/qwen_slp/lora/final"))
        if not self.adapter_dir.exists():
            raise FileNotFoundError(f"LoRA adapter not found: {self.adapter_dir}")

        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel

        self.tokenizer = AutoTokenizer.from_pretrained(self.adapter_dir)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        base_model = AutoModelForCausalLM.from_pretrained(
            q_cfg["model_name"],
            torch_dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32,
            device_map="auto",
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        self.model = PeftModel.from_pretrained(base_model, self.adapter_dir)
        self.model.to(self.device)
        self.model.eval()

        tok_cfg = self.cfg["sign_tokenizer"]
        self.sign_tokenizer = SignTokenizer.from_checkpoint(
            tok_cfg["checkpoint"], device=str(self.device)
        ).to(self.device)
        ckpt = torch.load(tok_cfg["checkpoint"], map_location="cpu", weights_only=False)
        self.stats = ckpt["stats"]
        self._stats_lang = {
            lcfg["iso_code"]: key for key, lcfg in self.cfg["languages"].items()
        }
        self.codebook_size = ckpt["config"]["codebook_size"]
        self.gen_cfg = q_cfg.get("generation", {})
        self.inf_cfg = self.cfg.get("inference", {})

    def generate(
        self,
        text: str,
        language: str = "ASL",
        num_frames: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        prompt = f"Translate to {language}: {text}\n"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.gen_cfg.get("max_new_tokens", 2048),
                do_sample=self.gen_cfg.get("do_sample", True),
                temperature=self.gen_cfg.get("temperature", 0.2),
                top_p=self.gen_cfg.get("top_p", 0.9),
                repetition_penalty=self.gen_cfg.get("repetition_penalty", 1.1),
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        generated = outputs[0][inputs["input_ids"].shape[1] :]
        text_out = self.tokenizer.decode(
            generated, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        parsed = parse_sign_output(text_out, self.codebook_size)
        if not any(parsed.values()):
            raise ValueError(f"No valid sign tokens generated for: {text}")

        ids = {
            part: torch.tensor(vals, dtype=torch.long, device=self.device).unsqueeze(0)
            for part, vals in parsed.items()
        }
        with torch.no_grad():
            norm = self.sign_tokenizer.decode(ids, num_frames=num_frames)[0].cpu().numpy()
        pose = denormalize_pose(norm, self.stats, self._stats_lang[language])
        pose = self._trim_frames(pose)
        if self.inf_cfg.get("smooth", True):
            pose = self._smooth_frames(pose, self.inf_cfg.get("smooth_window", 5))
        return pose, pose[:, 150:151]

    def generate_video(
        self,
        text: str,
        output_path: str | Path,
        language: str = "ASL",
        fps: int = 25,
        **kwargs,
    ) -> Path:
        pose, _ = self.generate(text, language=language, **kwargs)
        from src.rendering.skeleton import render_skeleton_animation

        render_skeleton_animation(
            pose=pose,
            output_path=output_path,
            fps=fps,
            title=f"{language}: {text[:50]}",
        )
        return Path(output_path)

    def _trim_frames(self, pose: np.ndarray) -> np.ndarray:
        threshold = self.inf_cfg.get("motion_threshold", 0.001)
        if pose.shape[0] < 3:
            return pose
        motion = np.abs(pose[1:, :150] - pose[:-1, :150]).mean(axis=1)
        active = motion > threshold
        if not active.any():
            return pose[: max(2, pose.shape[0])]
        last_active = np.where(active)[0][-1] + 2
        return pose[: min(last_active + 5, pose.shape[0])]

    def _smooth_frames(self, pose: np.ndarray, window: int = 5) -> np.ndarray:
        if pose.shape[0] < window:
            return pose
        try:
            from scipy.signal import savgol_filter

            return np.stack(
                [
                    savgol_filter(pose[:, i], window_length=window, polyorder=2)
                    for i in range(pose.shape[1])
                ],
                axis=1,
            )
        except ImportError:
            w = window if window % 2 == 1 else window + 1
            kernel = np.ones(w) / w
            return np.stack(
                [
                    np.convolve(pose[:, i], kernel, mode="same")
                    for i in range(pose.shape[1])
                ],
                axis=1,
            )
