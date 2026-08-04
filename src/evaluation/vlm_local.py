"""VLM evaluation using local Qwen3.5 with explicit GPU memory management."""

from __future__ import annotations
import json, re, io, base64, cv2
import numpy as np, torch
from typing import Optional

MODEL_OPTIONS = [
    {"name": "Qwen/Qwen3.5-4B", "vram_gb": 8, "priority": 1},
    {"name": "Qwen/Qwen3.5-2B", "vram_gb": 5, "priority": 2},
    {"name": "Qwen/Qwen3.5-9B", "vram_gb": 18, "priority": 3},
]

BODY_BONES = [(0,1),(1,2),(2,3),(3,4),(1,5),(5,6),(6,7)]
HAND_BONES = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
              (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
              (0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17)]

def _select_model():
    if not torch.cuda.is_available():
        return "Qwen/Qwen3.5-2B"
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    for opt in sorted(MODEL_OPTIONS, key=lambda x: x["priority"]):
        if vram >= opt["vram_gb"] * 1.2:
            return opt["name"]
    return MODEL_OPTIONS[-1]["name"]


class LocalVLMEvaluator:
    PROMPT = (
        'Evaluate this sign language skeleton animation (white=body, red=left-hand, green=right-hand).\n'
        'Text: "{text}" | Language: {language}\n'
        'Rate 1-5: semantic accuracy, motion fluency, hand clarity.\n'
        'JSON: {{"semantic_accuracy": int, "motion_fluency": int, "hand_clarity": int, "overall": float}}'
    )

    def __init__(self, model_name=None):
        self.model_name = model_name or _select_model()
        print(f"  VLM: selected {self.model_name}")
        self._model = None
        self._processor = None
        self._load_failed = False

    def _load(self):
        if self._load_failed or self._model is not None:
            return
        try:
            try:
                from transformers import AutoModelForImageTextToText, AutoProcessor
                model_cls, proc_cls = AutoModelForImageTextToText, AutoProcessor
            except ImportError:
                from transformers import AutoModel, AutoProcessor
                model_cls, proc_cls = AutoModel, AutoProcessor
            self._model = model_cls.from_pretrained(
                self.model_name,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                trust_remote_code=True,
            )
            self._processor = proc_cls.from_pretrained(
                self.model_name, trust_remote_code=True,
            )
            print(f"  VLM loaded: {self.model_name}")
        except Exception as e:
            print(f"  VLM not available: {e}")
            self._load_failed = True
            self._model = None

    def _unload(self):
        """Free GPU memory after eval."""
        if self._model is not None:
            del self._model
            self._model = None
            self._processor = None
            torch.cuda.empty_cache()

    def _extract_key_frames(self, pose, num_frames=4):
        T = pose.shape[0]
        step = max(1, (T - 1) // (num_frames - 1)) if T > num_frames else 1
        indices = list(range(0, T, step))[:num_frames]
        if indices[-1] != T - 1:
            indices.append(T - 1)

        body_all = pose[:, :24].reshape(T, 8, 3)[:, :, :2]
        lh_all = pose[:, 24:87].reshape(T, 21, 3)[:, :, :2]
        rh_all = pose[:, 87:150].reshape(T, 21, 3)[:, :, :2]
        all_xy = np.concatenate([body_all.reshape(T, -1, 2), lh_all.reshape(T, -1, 2), rh_all.reshape(T, -1, 2)], axis=1)
        valid = np.isfinite(all_xy)
        if not valid.any():
            return []
        xv, yv = all_xy[:, :, 0][valid[:, :, 0]], all_xy[:, :, 1][valid[:, :, 1]]
        pad = max((xv.max() - xv.min()) * 0.1, (yv.max() - yv.min()) * 0.1, 0.02)
        cw, ch = 480, 720
        sx = cw / (xv.max() - xv.min() + 2 * pad) if xv.max() > xv.min() else 1
        sy = ch / (yv.max() - yv.min() + 2 * pad) if yv.max() > yv.min() else 1
        s = min(sx, sy)
        ox, oy = cw / 2 - (xv.max() + xv.min()) / 2 * s, ch / 2 - (yv.max() + yv.min()) / 2 * s

        frames = []
        for idx in indices:
            canvas = np.zeros((ch, cw, 3), dtype=np.uint8)
            b = body_all[idx] * s + np.array([ox, oy])
            l = lh_all[idx] * s + np.array([ox, oy])
            r = rh_all[idx] * s + np.array([ox, oy])
            for i, j in BODY_BONES:
                if np.isfinite(b[i, 0]) and np.isfinite(b[j, 0]):
                    cv2.line(canvas, (int(b[i, 0]), int(b[i, 1])), (int(b[j, 0]), int(b[j, 1])), (255, 255, 255), 2, cv2.LINE_AA)
            for i, j in HAND_BONES:
                if np.isfinite(l[i, 0]) and np.isfinite(l[j, 0]):
                    cv2.line(canvas, (int(l[i, 0]), int(l[i, 1])), (int(l[j, 0]), int(l[j, 1])), (100, 100, 255), 2, cv2.LINE_AA)
                if np.isfinite(r[i, 0]) and np.isfinite(r[j, 0]):
                    cv2.line(canvas, (int(r[i, 0]), int(r[i, 1])), (int(r[j, 0]), int(r[j, 1])), (100, 255, 100), 2, cv2.LINE_AA)
            if np.isfinite(b[7, 0]) and np.isfinite(l[0, 0]):
                cv2.line(canvas, (int(b[7, 0]), int(b[7, 1])), (int(l[0, 0]), int(l[0, 1])), (100, 100, 255), 1, cv2.LINE_AA)
            if np.isfinite(b[4, 0]) and np.isfinite(r[0, 0]):
                cv2.line(canvas, (int(b[4, 0]), int(b[4, 1])), (int(r[0, 0]), int(r[0, 1])), (100, 255, 100), 1, cv2.LINE_AA)
            frames.append(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        return frames

    @torch.no_grad()
    def evaluate(self, pose_seq, text, language="ASL", num_key_frames=4):
        self._load()
        if self._model is None:
            return 0.0
        from PIL import Image
        frames = self._extract_key_frames(pose_seq, num_key_frames)
        if not frames:
            return 0.0
        pil_images = [Image.fromarray(f) for f in frames]
        prompt = self.PROMPT.format(text=text, language=language)
        try:
            messages = [{"role": "user", "content": [*[{"type": "image", "image": img} for img in pil_images],
                          {"type": "text", "text": prompt}]}]
            text_prompt = self._processor.apply_chat_template(messages, add_generation_prompt=True)
            inputs = self._processor(text=[text_prompt], images=pil_images, return_tensors="pt").to(self._model.device)
            generated_ids = self._model.generate(**inputs, max_new_tokens=256, temperature=0.3, do_sample=True)
            generated_ids = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
            result_text = self._processor.batch_decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
            result = self._parse(result_text)
            score = float(result.get("overall", 0.0))
            return score
        except Exception as e:
            print(f"  VLM error: {e}")
            self._unload()
            return 0.0

    def finish(self):
        """Unload VLM and free GPU memory after a batch of evaluations."""
        self._unload()

    def _parse(self, text):
        try:
            match = re.search(r'\{[^{}]*\}', text.replace('\n', ' '))
            return json.loads(match.group()) if match else {"overall": 0.0}
        except:
            return {"overall": 0.0}
