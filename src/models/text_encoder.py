"""Multilingual text encoder (sentence-transformers v5.x compatible)."""
from __future__ import annotations
from typing import List
import torch, torch.nn as nn
from torch.nn.utils.rnn import pad_sequence

class MultilingualTextEncoder(nn.Module):
    def __init__(self, model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                 output_dim=384, freeze=True, device="auto", max_length=256):
        super().__init__()
        self.output_dim = output_dim; self.max_length = max_length; self._dummy_mode = False
        if device == "auto": device = "cuda" if torch.cuda.is_available() else "cpu"
        self._dev = torch.device(device); self.st_model = None
        actual_dim = 384
        try:
            from sentence_transformers import SentenceTransformer
            self.st_model = SentenceTransformer(model_name, device=device)
            actual_dim = self.st_model.get_embedding_dimension()
            if freeze:
                for p in self.st_model.parameters(): p.requires_grad = False
                self.st_model.eval()
        except Exception as e:
            print(f"Warning: {e}. Using dummy."); self._dummy_mode = True
        self.proj = nn.Linear(actual_dim, output_dim)

    @property
    def device(self): return next(self.proj.parameters()).device

    def encode(self, texts, return_tensors=True):
        if self._dummy_mode or self.st_model is None:
            return self._dummy_encode(texts, return_tensors)
        with torch.no_grad():
            raw = self.st_model.encode(texts,
                output_value="token_embeddings",
                convert_to_tensor=True,
                show_progress_bar=False,
                normalize_embeddings=False)
            token_embeds = pad_sequence(raw, batch_first=True)
            token_embeds = self.proj(token_embeds)
            mask = torch.ones(token_embeds.size(0), token_embeds.size(1), dtype=torch.long, device=token_embeds.device)
            for i, t in enumerate(raw): mask[i, t.size(0):] = 0
        return (token_embeds, mask) if return_tensors else token_embeds.cpu().tolist()

    def _dummy_encode(self, texts, return_tensors=True):
        B, L = len(texts), min(self.max_length, 10)
        e = torch.randn(B, L, self.output_dim, device=self.device)
        m = torch.ones(B, L, dtype=torch.long, device=self.device)
        return (e, m) if return_tensors else e.cpu().tolist()

    def forward(self, texts):
        with torch.no_grad():
            if self.st_model is not None:
                emb = self.st_model.encode(texts, convert_to_tensor=True, show_progress_bar=False).to(self.device)
            else:
                emb = torch.randn(len(texts), self.output_dim, device=self.device)
        return self.proj(emb)
