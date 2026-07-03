"""Dual-language variant: shared encoder, per-language decoder heads."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from models.progressive_transformer import (
    PositionalEncoding,
    ProgressiveDecoderLayer,
    ProgressiveTransformer,
)


class DualLanguageTransformer(nn.Module):
    """Shared encoder, per-language decoders + heads.

    Each language in `lang_frame_dims` gets its own decoder stack,
    pose head (frame_dim output), and counter head.
    """

    def __init__(
        self,
        vocab_size: int,
        lang_frame_dims: dict[str, int],
        d_model: int = 512,
        nhead: int = 8,
        num_encoder_layers: int = 2,
        num_decoder_layers: int = 2,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        pad_id: int = 0,
        max_src_len: int = 512,
        max_tgt_len: int = 2048,
    ):
        super().__init__()
        self.d_model = d_model
        self.pad_id = pad_id
        self.languages = sorted(lang_frame_dims.keys())
        self.lang_frame_dims = lang_frame_dims

        # Shared text embedding + encoder
        self.src_embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.src_pos = PositionalEncoding(d_model, max_len=max_src_len, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead,
            dim_feedforward=dim_feedforward, dropout=dropout,
            batch_first=True, activation="relu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        # Per-language decoder stacks
        self.tgt_input_proj = nn.ModuleDict()
        self.tgt_pos = PositionalEncoding(d_model, max_len=max_tgt_len, dropout=dropout)
        self.decoders = nn.ModuleDict()
        self.pose_heads = nn.ModuleDict()
        self.counter_heads = nn.ModuleDict()

        for lang, fd in lang_frame_dims.items():
            self.tgt_input_proj[lang] = nn.Linear(fd + 1, d_model)
            decoder = nn.ModuleList([
                ProgressiveDecoderLayer(d_model, nhead, dim_feedforward, dropout)
                for _ in range(num_decoder_layers)
            ])
            self.decoders[lang] = decoder
            self.pose_heads[lang] = nn.Linear(d_model, fd)
            self.counter_heads[lang] = nn.Linear(d_model, 1)

    def encode(self, src, src_key_padding_mask=None):
        src_emb = self.src_pos(self.src_embed(src))
        return self.encoder(src_emb, src_key_padding_mask=src_key_padding_mask)

    def _build_tgt_inputs(self, tgt_poses, tgt_lengths):
        batch_size, max_len, _ = tgt_poses.shape
        device = tgt_poses.device
        dtype = tgt_poses.dtype
        counters = torch.zeros(batch_size, max_len, 1, device=device, dtype=dtype)
        for i in range(batch_size):
            length = int(tgt_lengths[i].item())
            if length > 1:
                counters[i, :length, 0] = torch.arange(length, device=device) / (length - 1)
        decoder_input_poses = torch.zeros_like(tgt_poses)
        decoder_input_poses[:, 1:, :] = tgt_poses[:, :-1, :]
        decoder_counters = torch.zeros_like(counters)
        decoder_counters[:, 1:, 0] = counters[:, :-1, 0]
        tgt_features = torch.cat([decoder_input_poses, decoder_counters], dim=-1)
        return tgt_features, counters, decoder_counters

    def _decode_step(
        self, tgt_features, memory, language, tgt_mask=None, memory_key_padding_mask=None
    ):
        tgt = self.tgt_pos(self.tgt_input_proj[language](tgt_features))
        for layer in self.decoders[language]:
            tgt = layer(
                tgt, memory,
                tgt_mask=tgt_mask,
                memory_key_padding_mask=memory_key_padding_mask,
            )
        return tgt

    def forward(self, src, tgt_poses, tgt_lengths, language, src_key_padding_mask=None):
        memory = self.encode(src, src_key_padding_mask=src_key_padding_mask)
        tgt_features, _, _ = self._build_tgt_inputs(tgt_poses, tgt_lengths)
        tgt_mask = ProgressiveTransformer._causal_mask(tgt_poses.size(1), tgt_poses.device)
        hidden = self._decode_step(tgt_features, memory, language, tgt_mask=tgt_mask, memory_key_padding_mask=src_key_padding_mask)
        return self.pose_heads[language](hidden), torch.sigmoid(self.counter_heads[language](hidden))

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
        """Autoregressive inference for a single language."""
        memory = self.encode(src, src_key_padding_mask=src_key_padding_mask)
        batch_size = src.size(0)
        device = src.device
        frame_dim = self.lang_frame_dims[language]

        poses = torch.zeros(batch_size, max_len, frame_dim, device=device)
        counters_out = torch.zeros(batch_size, max_len, 1, device=device)

        for step in range(max_len):
            if step == 0:
                tgt_features = torch.zeros(batch_size, 1, frame_dim + 1, device=device)
            else:
                counter_in = counters_out[:, step - 1 : step, :]
                pose_in = poses[:, step - 1 : step, :]
                tgt_features = torch.cat([pose_in, counter_in], dim=-1)

            tgt_mask = ProgressiveTransformer._causal_mask(tgt_features.size(1), device)
            hidden = self._decode_step(
                tgt_features, memory, language,
                tgt_mask=tgt_mask,
                memory_key_padding_mask=src_key_padding_mask,
            )
            pose_pred = self.pose_heads[language](hidden[:, -1:, :])
            counter_pred = torch.sigmoid(self.counter_heads[language](hidden[:, -1:, :]))

            poses[:, step : step + 1, :] = pose_pred
            if use_gt_counter and gt_length is not None and gt_length > 1:
                gt_counter = step / (gt_length - 1)
                counters_out[:, step, 0] = min(gt_counter, 1.0)
            else:
                counters_out[:, step, :] = counter_pred

            if not use_gt_counter and counter_pred.squeeze(-1).mean().item() >= 0.99:
                break

        return poses, counters_out
