"""Inference pipeline for Hierarchical Sign-Flow with Physics-RL."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from src.data.sign_data import denormalize_pose
from src.models.flow_dit import FlowDiT, sample_flow_matching
from src.models.hierarchical_tokenizer import HierarchicalSignTokenizer
from src.models.mano_refiner import MANOIKRefiner
from src.models.planner_vocab import add_plan_tokens, parse_plan_output
from src.utils.helpers import load_config


class HierarchicalSignPipeline:
    """Text -> Planner tokens -> Flow-DiT skeleton -> MANO-IK refined pose."""

    def __init__(
        self,
        config_path: str | Path,
        planner_adapter_dir: Optional[str | Path] = None,
        device: Optional[str] = None,
    ):
        self.cfg = load_config(config_path)
        q_cfg = self.cfg["qwen"]
        st_cfg = self.cfg["hierarchical_tokenizer"]
        fd_cfg = self.cfg["flow_dit"]
        rf_cfg = self.cfg.get("refiner", {})
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.adapter_dir = Path(
            planner_adapter_dir
            or q_cfg.get("adapter_dir", "outputs/hierarchical_slp/planner_lora/final")
        )
        if not self.adapter_dir.exists():
            raise FileNotFoundError(f"Planner LoRA adapter not found: {self.adapter_dir}")

        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel

        self.tokenizer = AutoTokenizer.from_pretrained(self.adapter_dir)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.semantic_size = st_cfg.get("semantic_codebook_size", 2048)
        self.kinematic_size = st_cfg.get("kinematic_codebook_size", 2048)
        self.semantic_levels = st_cfg.get("semantic_levels", 2)
        self.kinematic_levels = st_cfg.get("kinematic_levels", 2)
        add_plan_tokens(
            self.tokenizer,
            self.semantic_size,
            self.kinematic_size,
            self.semantic_levels,
            self.kinematic_levels,
        )
        base = AutoModelForCausalLM.from_pretrained(
            q_cfg["model_name"],
            torch_dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32,
            device_map="auto",
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        self.model = PeftModel.from_pretrained(base, self.adapter_dir).to(self.device)
        self.model.eval()

        self.sign_tokenizer = HierarchicalSignTokenizer.from_checkpoint(
            st_cfg["checkpoint"], device=str(self.device)
        ).to(self.device)
        self.flow_dit = FlowDiT.from_checkpoint(
            fd_cfg["checkpoint"], device=str(self.device)
        ).to(self.device)
        self.refiner = MANOIKRefiner(
            iterations=rf_cfg.get("iterations", 5),
            bone_tolerance=rf_cfg.get("bone_tolerance", 0.02),
            joint_angle_clamp=rf_cfg.get("joint_angle_clamp", -0.2),
            fine_tune=rf_cfg.get("finetune", False),
        ).to(self.device)
        ckpt = torch.load(st_cfg["checkpoint"], map_location="cpu", weights_only=False)
        self.stats = ckpt["stats"]
        self._stats_lang = {
            lcfg["iso_code"]: key for key, lcfg in self.cfg["languages"].items()
        }
        self.gen_cfg = q_cfg.get("generation", {})
        self.inf_cfg = self.cfg.get("inference", {})
        self.sample_steps = fd_cfg.get("sample_steps", 16)
        self.sigma_min = fd_cfg.get("sigma_min", 0.001)

    def _plan_ids_to_tensors(self, parsed: dict) -> Dict[str, Dict[str, torch.Tensor]]:
        out = {}
        for part in ["body", "lh", "rh"]:
            out[part] = {}
            for level, levels, size in [
                ("semantic", self.semantic_levels, self.semantic_size),
                ("kinematic", self.kinematic_levels, self.kinematic_size),
            ]:
                lists = parsed[part][level]
                max_len = max((len(lst) for lst in lists), default=1)
                rows = []
                for cb in range(levels):
                    lst = lists[cb]
                    rows.append(lst + [0] * (max_len - len(lst)))
                out[part][level] = torch.tensor(
                    rows, dtype=torch.long, device=self.device
                ).unsqueeze(0)
        return out

    def plan_to_pose(
        self,
        plan_text: str,
        language: str = "ASL",
        num_frames: Optional[int] = None,
    ) -> np.ndarray:
        parsed = parse_plan_output(
            plan_text,
            self.semantic_size,
            self.kinematic_size,
            self.semantic_levels,
            self.kinematic_levels,
        )
        has_tokens = any(
            any(len(lst) > 0 for lst in parsed[part][level])
            for part in ["body", "lh", "rh"]
            for level in ["semantic", "kinematic"]
        )
        if not has_tokens:
            raise ValueError(f"No valid plan tokens generated: {plan_text}")
        plan_ids = self._plan_ids_to_tensors(parsed)
        with torch.no_grad():
            cond = self.flow_dit.condition_encoder(plan_ids, language)
            if num_frames is None:
                duration_bucket = int(parsed.get("_duration", 0))
                num_frames = max(32, int(round(duration_bucket / 32 * 256)))
            norm = sample_flow_matching(
                self.flow_dit,
                cond,
                num_frames,
                steps=self.sample_steps,
                sigma_min=self.sigma_min,
            )[0].cpu().numpy()
        pose = denormalize_pose(norm, self.stats, self._stats_lang[language])
        pose = self._apply_refiner(pose)
        pose = self._trim_frames(pose)
        if self.inf_cfg.get("smooth", True):
            pose = self._smooth_frames(pose, self.inf_cfg.get("smooth_window", 5))
        return pose

    def _apply_refiner(self, pose: np.ndarray) -> np.ndarray:
        pose_t = torch.from_numpy(pose[:, :150]).unsqueeze(0).to(self.device)
        with torch.no_grad():
            refined = self.refiner(pose_t)[0].cpu().numpy()
        out = pose.copy()
        out[:, :150] = refined
        return out

    def generate(
        self,
        text: str,
        language: str = "ASL",
        num_frames: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        prompt = f"Translate to {language}: {text}\nPlan: "
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.gen_cfg.get("max_new_tokens", 512),
                do_sample=self.gen_cfg.get("do_sample", True),
                temperature=self.gen_cfg.get("temperature", 0.2),
                top_p=self.gen_cfg.get("top_p", 0.9),
                repetition_penalty=self.gen_cfg.get("repetition_penalty", 1.1),
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        generated = outputs[0][inputs["input_ids"].shape[1]:]
        text_out = self.tokenizer.decode(
            generated, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        pose = self.plan_to_pose(text_out, language=language, num_frames=num_frames)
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
