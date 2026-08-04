"""End-to-end inference: text -> pose -> skeleton animation."""

from __future__ import annotations
from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np, torch, yaml
from src.models.text_encoder import MultilingualTextEncoder
from src.models.backbone import DiffusionTransformer
from src.models.diffusion import GaussianDiffusion


def _infer_model_config(ckpt: dict) -> dict:
    state = ckpt.get("diffusion_state", {})
    pp = state.get("denoiser.pose_proj.weight")
    d_model = pp.shape[0] if pp is not None else 512
    pose_dim = (pp.shape[1] - 1) if pp is not None else 150
    tp = state.get("denoiser.text_proj.weight")
    text_dim = tp.shape[1] if tp is not None else 384
    dim_ff = None
    for k, v in state.items():
        if "ffn.0.weight" in k:
            dim_ff = v.shape[0]
            break
    dim_ff = dim_ff or d_model * 4
    nhead = 4
    for h in [8, 4, 2, 16, 1]:
        if d_model % h == 0:
            nhead = h; break
    num_layers = sum(1 for k in state if "blocks." in k and ".norm1.weight" in k)
    return {"d_model": d_model, "pose_dim": pose_dim, "text_dim": text_dim,
            "nhead": nhead, "num_layers": num_layers, "dim_feedforward": dim_ff, "dropout": 0.1}


class SignLanguagePipeline:
    def __init__(self, checkpoint_path, config_path=None, device=None):
        self.cp = Path(checkpoint_path)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(self.cp, map_location=self.device, weights_only=False)
        self.cfg = ckpt.get("config", {})
        if config_path:
            with open(config_path) as f:
                self.cfg = {**self.cfg, **yaml.safe_load(f)}

        mc = _infer_model_config(ckpt)
        diff_cfg = self.cfg.get("diffusion", {})
        te_cfg = self.cfg.get("text_encoder", {})
        self.text_encoder = MultilingualTextEncoder(
            model_name=te_cfg.get("model_name", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
            output_dim=mc["text_dim"], freeze=True)
        self.text_encoder.to(self.device); self.text_encoder.eval()

        backbone = DiffusionTransformer(**mc)
        self.diffusion = GaussianDiffusion(denoiser=backbone,
            timesteps=diff_cfg.get("timesteps", 1000),
            beta_start=diff_cfg.get("beta_start", 0.0001),
            beta_end=diff_cfg.get("beta_end", 0.02),
            schedule=diff_cfg.get("schedule", "linear"), pose_dim=mc["pose_dim"])
        self.diffusion.load_state_dict(ckpt["diffusion_state"], strict=True)
        self.diffusion.to(self.device); self.diffusion.eval()

        self.inf_cfg = self.cfg.get("inference", {})
        self.diff_cfg = diff_cfg
        self._y_means: Dict[str, np.ndarray] = {}
        self._y_stds: Dict[str, np.ndarray] = {}
        # Auto-load norm stats from training data
        self._auto_load_norm_stats()

    def _auto_load_norm_stats(self):
        """Compute mean/std from each language's train.skels."""
        from src.data.dataset import SignLanguageDataset
        lang_cfgs = self.cfg.get("languages", {})
        for lang, lcfg in lang_cfgs.items():
            data_dir = Path(lcfg["data_dir"])
            if not data_dir.exists():
                continue
            ds = SignLanguageDataset(data_dir=data_dir, split="train", max_samples=5000, language=lcfg["iso_code"], normalize=False)
            self.set_normalization(lcfg["iso_code"], ds.y_mean, ds.y_std)
            print(f"[{lcfg['iso_code']}] norm stats loaded: mean={ds.y_mean.mean():.4f}, std={ds.y_std.mean():.4f}")

    def set_normalization(self, language, y_mean, y_std):
        self._y_means[language] = np.asarray(y_mean).reshape(1, -1)
        self._y_stds[language] = np.maximum(np.asarray(y_std).reshape(1, -1), 1e-6)

    @torch.no_grad()
    def generate(self, text, language="ASL", num_frames=None, sampling_steps=None):
        if num_frames is None: num_frames = self.inf_cfg.get("max_frames", 256)
        if sampling_steps is None: sampling_steps = self.diff_cfg.get("sampling_steps", 50)
        token_emb, text_mask = self.text_encoder.encode([text], return_tensors=True)
        token_emb, text_mask = token_emb.to(self.device), text_mask.to(self.device).bool()
        mode = self.diff_cfg.get("sampling_mode", "ddim")
        raw = self.diffusion.ddim_sample(token_emb, text_mask, num_frames=num_frames, sampling_steps=sampling_steps, eta=self.diff_cfg.get("eta", 0.0), cfg_scale=self.diff_cfg.get("cfg_scale", 0.0)) if mode != "ddpm" else self.diffusion.ddpm_sample(token_emb, text_mask, num_frames=num_frames, cfg_scale=self.diff_cfg.get("cfg_scale", 0.0))
        pose_np = raw[0].cpu().numpy()
        # Denormalize
        if language in self._y_means and language in self._y_stds:
            pose_np = pose_np * self._y_stds[language] + self._y_means[language]
        pose_np = self._trim_frames(pose_np)
        if self.inf_cfg.get("smooth", False):
            pose_np = self._smooth_frames(pose_np, self.inf_cfg.get("smooth_window", 5))
        return pose_np, pose_np[:, 150:151]

    def _trim_frames(self, pose):
        threshold = self.inf_cfg.get("motion_threshold", 0.001)
        if pose.shape[0] < 3: return pose
        motion = np.abs(pose[1:, :150] - pose[:-1, :150]).mean(axis=1)
        active = motion > threshold
        if not active.any(): return pose[:max(2, pose.shape[0])]
        last_active = np.where(active)[0][-1] + 2
        return pose[:min(last_active + 5, pose.shape[0])]

    def _smooth_frames(self, pose, window=5):
        """Savitzky-Golay time smoothing per dimension; removes jitter."""
        if pose.shape[0] < window:
            return pose
        try:
            from scipy.signal import savgol_filter
            return np.stack([
                savgol_filter(pose[:, i], window_length=window, polyorder=2)
                for i in range(pose.shape[1])
            ], axis=1)
        except ImportError:
            # fallback: moving average with odd window
            w = window if window % 2 == 1 else window + 1
            kernel = np.ones(w) / w
            return np.stack([
                np.convolve(pose[:, i], kernel, mode="same")
                for i in range(pose.shape[1])
            ], axis=1)

    def generate_video(self, text, output_path, language="ASL", fps=25, **kwargs):
        pose, _ = self.generate(text, language=language, **kwargs)
        from src.rendering.skeleton import render_skeleton_animation
        render_skeleton_animation(pose=pose, output_path=output_path, fps=fps, title=f"{language}: {text[:50]}")
        return Path(output_path)
