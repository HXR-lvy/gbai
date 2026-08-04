"""Loss functions: hand-weighted MSE for v-prediction (150 dims)."""
import torch
from typing import Optional

def build_pose_weights(pose_dim=150, hand_weight=3.0):
    """Per-dim weights: body(8*3=24)=1x, LH(21*3=63)=3x, RH(21*3=63)=3x."""
    w = torch.ones(pose_dim)
    w[24:87] = hand_weight; w[87:150] = hand_weight
    return w

def motion_smoothness_loss(pred, mask=None):
    if pred.size(1) < 3: return torch.tensor(0.0, device=pred.device)
    accel = pred[:,2:] - 2*pred[:,1:-1] + pred[:,:-2]
    loss = (accel**2).mean(dim=-1)
    if mask is not None:
        m = mask[:,2:].float(); loss = (loss*m).sum() / m.sum().clamp(min=1)
    else: loss = loss.mean()
    return loss
