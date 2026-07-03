"""Progressive Transformer for text-to-pose (SignLLM / Saunders ECCV 2020)."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
from torch import Tensor, nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.size(1)
        x = x + self.pe[:, :length]
        return self.dropout(x)


class ProgressiveDecoderLayer(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        attn_out, _ = self.self_attn(tgt, tgt, tgt, attn_mask=tgt_mask, need_weights=False)
        tgt = self.norm1(tgt + self.dropout(attn_out))
        attn_out, _ = self.cross_attn(
            tgt,
            memory,
            memory,
            key_padding_mask=memory_key_padding_mask,
            need_weights=False,
        )
        tgt = self.norm2(tgt + self.dropout(attn_out))
        ff = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        return self.norm3(tgt + self.dropout(ff))


class ProgressiveTransformer(nn.Module):
    """
    Encoder-decoder transformer with counter decoding for continuous pose generation.

    Source: discrete text tokens. Target: autoregressive pose frames + counter (0→1).
  """

    def __init__(
        self,
        vocab_size: int,
        frame_dim: int,
        d_model: int = 512,
        nhead: int = 8,
        num_encoder_layers: int = 2,
        num_decoder_layers: int = 2,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        pad_id: int = 0,
        max_src_len: int = 512,
        max_tgt_len: int = 2048,
        tgt_input_proj: nn.Module | None = None,
        pose_head: nn.Module | None = None,
    ):
        super().__init__()
        self.frame_dim = frame_dim
        self.d_model = d_model
        self.pad_id = pad_id

        self.src_embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.src_pos = PositionalEncoding(d_model, max_len=max_src_len, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="relu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        self.tgt_input_proj = tgt_input_proj or nn.Linear(frame_dim + 1, d_model)
        self.tgt_pos = PositionalEncoding(d_model, max_len=max_tgt_len, dropout=dropout)
        self.decoder_layers = nn.ModuleList(
            [
                ProgressiveDecoderLayer(d_model, nhead, dim_feedforward, dropout)
                for _ in range(num_decoder_layers)
            ]
        )
        self.pose_head = pose_head or nn.Linear(d_model, frame_dim)
        self.counter_head = nn.Linear(d_model, 1)

    def encode(
        self,
        src: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        src_emb = self.src_pos(self.src_embed(src))
        return self.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)

    def _build_tgt_inputs(
        self,
        tgt_poses: torch.Tensor,
        tgt_lengths: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, max_len, _ = tgt_poses.shape
        counters = torch.zeros(batch_size, max_len, 1, device=tgt_poses.device, dtype=tgt_poses.dtype)
        for index in range(batch_size):
            length = int(tgt_lengths[index].item())
            if length <= 1:
                continue
            counters[index, :length, 0] = torch.arange(length, device=tgt_poses.device) / (length - 1)

        decoder_input_poses = torch.zeros_like(tgt_poses)
        decoder_input_poses[:, 1:, :] = tgt_poses[:, :-1, :]
        decoder_counters = torch.zeros_like(counters)
        decoder_counters[:, 1:, 0] = counters[:, :-1, 0]
        tgt_features = torch.cat([decoder_input_poses, decoder_counters], dim=-1)
        return tgt_features, counters, decoder_counters

    def _decode(
        self,
        tgt_features: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        tgt = self.tgt_pos(self.tgt_input_proj(tgt_features))
        for layer in self.decoder_layers:
            tgt = layer(
                tgt,
                memory,
                tgt_mask=tgt_mask,
                memory_key_padding_mask=memory_key_padding_mask,
            )
        return tgt

    def forward(
        self,
        src: torch.Tensor,
        tgt_poses: torch.Tensor,
        tgt_lengths: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        memory = self.encode(src, src_key_padding_mask=src_key_padding_mask)
        tgt_features, _, _ = self._build_tgt_inputs(tgt_poses, tgt_lengths)
        tgt_mask = self._causal_mask(tgt_features.size(1), tgt_features.device)
        hidden = self._decode(
            tgt_features,
            memory,
            tgt_mask=tgt_mask,
            memory_key_padding_mask=src_key_padding_mask,
        )
        pred_poses = self.pose_head(hidden)
        pred_counters = torch.sigmoid(self.counter_head(hidden))
        return pred_poses, pred_counters

    @torch.no_grad()
    def generate(
        self,
        src: torch.Tensor,
        max_len: int,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        use_gt_counter: bool = False,
        gt_length: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Autoregressive inference with optional ground-truth counter driving."""
        memory = self.encode(src, src_key_padding_mask=src_key_padding_mask)
        batch_size = src.size(0)
        device = src.device

        poses = torch.zeros(batch_size, max_len, self.frame_dim, device=device)
        counters_out = torch.zeros(batch_size, max_len, 1, device=device)

        for step in range(max_len):
            if step == 0:
                tgt_features = torch.zeros(batch_size, 1, self.frame_dim + 1, device=device)
            else:
                counter_in = counters_out[:, step - 1 : step, :]
                pose_in = poses[:, step - 1 : step, :]
                tgt_features = torch.cat([pose_in, counter_in], dim=-1)

            tgt_mask = self._causal_mask(tgt_features.size(1), device)
            hidden = self._decode(
                tgt_features,
                memory,
                tgt_mask=tgt_mask,
                memory_key_padding_mask=src_key_padding_mask,
            )
            pose_pred = self.pose_head(hidden[:, -1:, :])
            counter_pred = torch.sigmoid(self.counter_head(hidden[:, -1:, :]))

            poses[:, step : step + 1, :] = pose_pred
            if use_gt_counter and gt_length is not None and gt_length > 1:
                gt_counter = step / (gt_length - 1)
                counters_out[:, step, 0] = min(gt_counter, 1.0)
            else:
                counters_out[:, step, :] = counter_pred

            if not use_gt_counter and counter_pred.squeeze(-1).mean().item() >= 0.99:
                break

        return poses, counters_out

    @staticmethod
    def _causal_mask(length: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones(length, length, device=device) * float("-inf"), diagonal=1)


class MLSFProgressiveTransformer(nn.Module):
    """
    Multi-Language Switching Framework stub: one ProgressiveTransformer per language.

    SignLLM MLSF mode — extend with per-language Enc-Dec groups.
    """

    def __init__(self, languages: list[str], **model_kwargs):
        super().__init__()
        self.languages = languages
        self.models = nn.ModuleDict(
            {lang: ProgressiveTransformer(**model_kwargs) for lang in languages}
        )

    def forward(self, src, tgt_poses, tgt_lengths, language: str, src_key_padding_mask=None):
        return self.models[language](src, tgt_poses, tgt_lengths, src_key_padding_mask)

    @torch.no_grad()
    def generate(
        self,
        src: torch.Tensor,
        max_len: int,
        language: str,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        use_gt_counter: bool = False,
        gt_length: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.models[language].generate(
            src,
            max_len,
            src_key_padding_mask=src_key_padding_mask,
            use_gt_counter=use_gt_counter,
            gt_length=gt_length,
        )
