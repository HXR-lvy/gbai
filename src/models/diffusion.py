"""Diffusion with v-prediction, counter excluded from noise."""

from __future__ import annotations
import torch, torch.nn as nn
from typing import Optional

def _linear_beta(t, s=0.0001, e=0.02):
    return torch.linspace(s, e, t)
def _cosine_beta(t, s=0.008):
    steps = t + 1; x = torch.linspace(0, t, steps)
    ac = torch.cos(((x/t)+s)/(1+s)*torch.pi*0.5)**2; ac = ac / ac[0]
    return torch.clip(1-(ac[1:]/ac[:-1]), 0.0001, 0.999)

class GaussianDiffusion(nn.Module):
    """v-prediction: model predicts v = sqrt(a_cum)*noise - sqrt(1-a_cum)*x0.
       Counter excluded from diffusion — passed as clean conditioning."""
    def __init__(self, denoiser, timesteps=1000, beta_start=0.0001, beta_end=0.02, schedule="linear", pose_dim=150):
        super().__init__()
        self.denoiser = denoiser; self.T = timesteps; self.pose_dim = pose_dim
        betas = _cosine_beta(timesteps) if schedule == "cosine" else _linear_beta(timesteps, beta_start, beta_end)
        alphas = 1 - betas; ac = torch.cumprod(alphas, dim=0)
        for n, v in [("betas",betas), ("alphas",alphas), ("alphas_cumprod",ac),
                     ("sqrt_ac",ac.sqrt()), ("sqrt_1m_ac",(1-ac).sqrt())]:
            self.register_buffer(n, v, persistent=False)

    def q_sample(self, x0_pose, t, noise=None):
        """Add noise to pose only (150 dims), counter untouched."""
        if noise is None: noise = torch.randn_like(x0_pose)
        sa = self.sqrt_ac[t].view(-1,1,1); s1ma = self.sqrt_1m_ac[t].view(-1,1,1)
        return sa * x0_pose + s1ma * noise, noise

    def compute_loss(self, x0, text_emb, pose_mask=None, text_mask=None, pose_weights=None,
                    text_drop_prob=0.1, motion_weight=0.0):
        B, dev = x0.size(0), x0.device
        x0_pose = x0[:, :, :self.pose_dim]       # clean pose
        counter = x0[:, :, self.pose_dim:]        # clean counter (not noised)
        t = torch.randint(0, self.T, (B,), device=dev)
        xt_pose, noise = self.q_sample(x0_pose, t)
        # Build v-target: v = sqrt(ac)*noise - sqrt(1-ac)*x0
        sa = self.sqrt_ac[t].view(-1,1,1); s1ma = self.sqrt_1m_ac[t].view(-1,1,1)
        v_target = sa * noise - s1ma * x0_pose
        # Model input: [noisy_pose, clean_counter]
        xt = torch.cat([xt_pose, counter], dim=-1)
        # Classifier-free guidance: randomly drop text conditioning
        use_text = text_emb
        use_mask = text_mask
        if text_drop_prob > 0:
            drop = torch.rand(B, device=dev) < text_drop_prob
            if drop.any():
                zero_emb = torch.zeros_like(text_emb)
                zero_mask = torch.zeros_like(text_mask)
                use_text = torch.where(drop.view(-1, 1, 1), zero_emb, text_emb)
                use_mask = torch.where(drop.view(-1, 1), zero_mask, text_mask)
        v_pred = self.denoiser(xt, t, use_text, pose_mask, use_mask)
        diff = (v_pred - v_target) ** 2
        if pose_weights is not None:
            diff = diff * pose_weights.to(dev).view(1,1,-1)
        if pose_mask is not None:
            m = pose_mask.unsqueeze(-1).float(); diff = diff * m; denom = m.sum() * diff.size(-1)
        else: denom = diff.numel()
        loss = diff.sum() / max(denom, 1.0)
        # Motion smoothness on predicted x0 (penalizes high-frequency jitter)
        if motion_weight > 0:
            x0_pred = sa * xt_pose - s1ma * v_pred[:, :, :self.pose_dim]
            if pose_mask is not None and pose_mask.size(1) >= 3:
                accel = x0_pred[:, 2:] - 2 * x0_pred[:, 1:-1] + x0_pred[:, :-2]
                sm = (accel ** 2).mean(dim=-1)
                mm = pose_mask[:, 2:].float()
                smooth = (sm * mm).sum() / mm.sum().clamp(min=1)
            else:
                smooth = torch.tensor(0.0, device=dev)
            loss = loss + motion_weight * smooth
        return loss

    @torch.no_grad()
    def ddim_sample(self, text_emb, text_mask, num_frames, sampling_steps=50, eta=0.0, cfg_scale=0.0):
        B, dev = text_emb.size(0), text_emb.device
        pd = self.pose_dim
        xt_pose = torch.randn(B, num_frames, pd, device=dev)  # pure noise for pose
        counter = torch.arange(num_frames, device=dev).float() / max(num_frames-1, 1)
        counter = counter.view(1, -1, 1).expand(B, -1, -1)     # linear counter
        pm = torch.ones(B, num_frames, dtype=torch.bool, device=dev)
        si = torch.linspace(self.T-1, 0, sampling_steps, device=dev).long()
        if cfg_scale > 0:
            uncond_emb = torch.zeros_like(text_emb)
            uncond_mask = torch.zeros_like(text_mask)
        for i, step in enumerate(si):
            t = torch.full((B,), step, device=dev)
            xt = torch.cat([xt_pose, counter], dim=-1)
            v_pred = self.denoiser(xt, t, text_emb, pm, text_mask)
            if cfg_scale > 0:
                v_uncond = self.denoiser(xt, t, uncond_emb, pm, uncond_mask)
                v_pred = v_uncond + cfg_scale * (v_pred - v_uncond)
            # v = sqrt(ac)*noise - sqrt(1-ac)*x0 => x0 = sqrt(ac)*xt - sqrt(1-ac)*v
            sa_t = self.sqrt_ac[step]; s1ma_t = self.sqrt_1m_ac[step]
            x0_pred = sa_t * xt_pose - s1ma_t * v_pred[:,:,:pd]
            a_prev = self.alphas_cumprod[si[i+1]] if i < len(si)-1 else torch.tensor(1.0, device=dev)
            # Recover noise direction
            eps = (xt_pose - sa_t * x0_pred) / s1ma_t.clamp(min=1e-6)
            sigma = eta * ((1-a_prev)/(1-self.alphas_cumprod[step])*(1-self.alphas_cumprod[step]/a_prev)).sqrt() if eta>0 else 0.0
            xt_pose = a_prev.sqrt() * x0_pred + (1 - a_prev - sigma**2).sqrt().clamp(min=0) * eps
            if sigma > 0: xt_pose += sigma * torch.randn_like(xt_pose)
        return torch.cat([xt_pose, counter], dim=-1)

    @torch.no_grad()
    def ddpm_sample(self, text_emb, text_mask, num_frames, cfg_scale=0.0):
        B, dev = text_emb.size(0), text_emb.device
        pd = self.pose_dim
        xt_pose = torch.randn(B, num_frames, pd, device=dev)
        counter = torch.arange(num_frames, device=dev).float()/max(num_frames-1,1)
        counter = counter.view(1,-1,1).expand(B,-1,-1)
        pm = torch.ones(B, num_frames, dtype=torch.bool, device=dev)
        if cfg_scale > 0:
            uncond_emb = torch.zeros_like(text_emb)
            uncond_mask = torch.zeros_like(text_mask)
        for step in reversed(range(self.T)):
            t = torch.full((B,), step, device=dev)
            xt = torch.cat([xt_pose, counter], dim=-1)
            v_pred = self.denoiser(xt, t, text_emb, pm, text_mask)
            if cfg_scale > 0:
                v_uncond = self.denoiser(xt, t, uncond_emb, pm, uncond_mask)
                v_pred = v_uncond + cfg_scale * (v_pred - v_uncond)
            sa_t = self.sqrt_ac[step]; s1ma_t = self.sqrt_1m_ac[step]
            x0_pred = sa_t * xt_pose - s1ma_t * v_pred[:,:,:pd]
            eps = (xt_pose - sa_t * x0_pred) / s1ma_t.clamp(min=1e-6)
            a_t = self.alphas_cumprod[step]
            a_prev = self.alphas_cumprod[step-1] if step>0 else torch.tensor(1.0,device=dev)
            b_t = self.betas[step]
            noise_add = torch.randn_like(xt_pose) if step>0 else torch.zeros_like(xt_pose)
            xt_pose = (1/self.alphas[step].sqrt())*(xt_pose - b_t/(1-a_t).sqrt()*eps) + (b_t*(1-a_prev)/(1-a_t)).sqrt()*noise_add
        return torch.cat([xt_pose, counter], dim=-1)
