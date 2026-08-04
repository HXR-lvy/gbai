"""VLM evaluation via API (GPT-4V, Claude, Gemini) with key-frame encoding."""

from __future__ import annotations

import base64
import io
import json
import os
import re
from typing import List, Optional

import cv2
import numpy as np
from PIL import Image


# Shared skeleton rendering (same as vlm_local.py)
BODY_BONES = [
    (0, 1), (0, 4), (1, 2), (2, 3), (4, 5), (5, 6),
    (1, 7), (4, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (15, 17), (15, 19), (15, 21),
    (16, 18), (16, 20), (16, 22),
    (23, 25), (25, 27), (24, 26), (26, 28),
]
HAND_BONES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


def _extract_key_frames(pose: np.ndarray, num_frames: int = 4) -> List[np.ndarray]:
    """Render skeleton key frames as RGB numpy arrays."""
    T = pose.shape[0]
    if T <= num_frames:
        indices = list(range(T))
    else:
        step = max(1, (T - 1) // (num_frames - 1))
        indices = list(range(0, T, step))[:num_frames]
        if indices[-1] != T - 1:
            indices.append(T - 1)

    body_all = pose[:, :24].reshape(T, 8, 3)
lh_all = pose[:, 24:87].reshape(T, 21, 3)
rh_all = pose[:, 87:150].reshape(T, 21, 3)
body_xy = body_all[:, :, :2]
lh_xy = lh_all[:, :, :2]
rh_xy = rh_all[:, :, :2]
all_xy = np.concatenate([body_xy.reshape(T, -1, 2), lh_xy.reshape(T, -1, 2), rh_xy.reshape(T, -1, 2)], axis=1)
valid = np.isfinite(all_xy)
if not valid.any():
    return []
x_vals = all_xy[:, :, 0][valid[:, :, 0]]
y_vals = all_xy[:, :, 1][valid[:, :, 1]]
pad = max((x_vals.max() - x_vals.min()) * 0.1, (y_vals.max() - y_vals.min()) * 0.1, 0.02)
cw, ch = 480, 720
scale_x = cw / (x_vals.max() - x_vals.min() + 2 * pad) if x_vals.max() > x_vals.min() else 1
scale_y = ch / (y_vals.max() - y_vals.min() + 2 * pad) if y_vals.max() > y_vals.min() else 1
scale = min(scale_x, scale_y)
ox = cw / 2 - (x_vals.max() + x_vals.min()) / 2 * scale
oy = ch / 2 - (y_vals.max() + y_vals.min()) / 2 * scale
frames = []
for idx in indices:
    canvas = np.zeros((ch, cw, 3), dtype=np.uint8)
    body = body_xy[idx] * scale + np.array([ox, oy])
    lh = lh_xy[idx] * scale + np.array([ox, oy])
    rh = rh_xy[idx] * scale + np.array([ox, oy])
    for i, j in [(0,1),(1,2),(2,3),(3,4),(1,5),(5,6),(6,7)]:
        if np.isfinite(body[i,0]) and np.isfinite(body[j,0]):
            cv2.line(canvas, (int(body[i,0]),int(body[i,1])), (int(body[j,0]),int(body[j,1])), (255,255,255), 2, cv2.LINE_AA)
    for i, j in [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),(0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17)]:
        if i < 21 and j < 21:
            if np.isfinite(lh[i,0]) and np.isfinite(lh[j,0]):
                cv2.line(canvas, (int(lh[i,0]),int(lh[i,1])), (int(lh[j,0]),int(lh[j,1])), (100,100,255), 2, cv2.LINE_AA)
            if np.isfinite(rh[i,0]) and np.isfinite(rh[j,0]):
                cv2.line(canvas, (int(rh[i,0]),int(rh[i,1])), (int(rh[j,0]),int(rh[j,1])), (100,255,100), 2, cv2.LINE_AA)
    if np.isfinite(body[7,0]) and np.isfinite(lh[0,0]):
        cv2.line(canvas, (int(body[7,0]),int(body[7,1])), (int(lh[0,0]),int(lh[0,1])), (100,100,255), 1.5, cv2.LINE_AA)
    if np.isfinite(body[4,0]) and np.isfinite(rh[0,0]):
        cv2.line(canvas, (int(body[4,0]),int(body[4,1])), (int(rh[0,0]),int(rh[0,1])), (100,255,100), 1.5, cv2.LINE_AA)
    frames.append(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    return frames


class APIVLMEvaluator:
    """Evaluates sign language animations using cloud VLM APIs."""

    PROMPT_TEMPLATE = (
        "You are evaluating a sign language animation shown as {n_frames} key frames "
        "from a skeleton sequence on a dark background (white=body, red=left hand, green=right hand).\n\n"
        'Text: "{text}" | Language: {language}\n\n'
        "Rate 1-5: semantic accuracy, motion fluency, hand clarity.\n"
        'Output JSON: {{"semantic_accuracy": int, "motion_fluency": int, "hand_clarity": int, "overall": float, "comment": "brief"}}'
    )

    def __init__(self, provider: str = "openai", model: str = "gpt-4o",
                 api_key: Optional[str] = None, base_url: Optional[str] = None):
        self.provider = provider
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.client = None
        if provider == "openai":
            try:
                from openai import OpenAI
                self.client = OpenAI(api_key=self.api_key, base_url=base_url)
            except ImportError:
                print("Warning: pip install openai")

    def evaluate(self, pose_seq: np.ndarray, text: str, language: str = "ASL",
                 num_key_frames: int = 4) -> float:
        frames = _extract_key_frames(pose_seq, num_key_frames)
        if not frames:
            return 0.0

        prompt = self.PROMPT_TEMPLATE.format(
            n_frames=len(frames), text=text, language=language,
        )

        # Encode frames as base64 JPEG
        image_contents = []
        for frame in frames:
            buf = io.BytesIO()
            Image.fromarray(frame).save(buf, format="JPEG", quality=70)
            b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            image_contents.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"},
            })

        if not self.client:
            return 0.0

        try:
            messages = [{"role": "user", "content": [*image_contents, {"type": "text", "text": prompt}]}]
            response = self.client.chat.completions.create(
                model=self.model, messages=messages, max_tokens=300, temperature=0.3,
            )
            text_out = response.choices[0].message.content
            result = self._parse(text_out)
            return float(result.get("overall", 0.0))
        except Exception as e:
            print(f"  VLM API error: {e}")
            return 0.0

    def _parse(self, text: str) -> dict:
        try:
            match = re.search(r'\{[^{}]*\}', text.replace('\n', ' '))
            if match:
                return json.loads(match.group())
        except (json.JSONDecodeError, AttributeError):
            pass
        return {"overall": 0.0}
