"""Qwen token vocabulary helpers for discrete sign tokens."""

from __future__ import annotations

from typing import Dict, List


SIGN_MARKERS = ["<|sign_asl|>", "<|sign_gsl|>"]
PART_MARKERS = ["<|body|>", "<|lh|>", "<|rh|>"]
PART_NAMES = ["body", "lh", "rh"]
SIGN_TOKEN_PREFIX = "sign_t"


def add_sign_tokens(tokenizer, codebook_size: int):
    """Add language/part markers plus 3*codebook_size skeleton tokens."""
    token_strings = SIGN_MARKERS + PART_MARKERS
    total = codebook_size * 3
    token_strings += [f"{SIGN_TOKEN_PREFIX}{i}" for i in range(total)]
    added = tokenizer.add_tokens(token_strings, special_tokens=False)
    return added


def sign_token_str(part: str, idx: int, codebook_size: int) -> str:
    offsets = {"body": 0, "lh": codebook_size, "rh": codebook_size * 2}
    return f"{SIGN_TOKEN_PREFIX}{offsets[part] + idx}"


def parse_sign_output(text: str, codebook_size: int) -> Dict[str, List[int]]:
    """Parse generated text into per-part token id lists."""
    offsets = {"body": 0, "lh": codebook_size, "rh": codebook_size * 2}
    result: Dict[str, List[int]] = {p: [] for p in PART_NAMES}
    current = None
    for tok in text.replace(",", " ").split():
        if tok in PART_MARKERS:
            current = tok.strip("<|>")
            continue
        if current is not None and tok.startswith(SIGN_TOKEN_PREFIX):
            raw = tok[len(SIGN_TOKEN_PREFIX) :]
            if not raw.isdigit():
                continue
            value = int(raw)
            if 0 <= value < codebook_size * 3:
                result[current].append(value - offsets[current])
    # Fallback: accept body ids without explicit markers.
    if not any(result.values()):
        for tok in text.replace(",", " ").split():
            if tok.startswith(SIGN_TOKEN_PREFIX) and tok[len(SIGN_TOKEN_PREFIX) :].isdigit():
                value = int(tok[len(SIGN_TOKEN_PREFIX) :])
                if 0 <= value < codebook_size:
                    result["body"].append(value)
    return result


def format_output_tokens(
    token_ids: Dict[str, List[int]],
    codebook_size: int,
    language: str = "ASL",
) -> str:
    lang_marker = "<|sign_asl|>" if language.upper() == "ASL" else "<|sign_gsl|>"
    pieces = [lang_marker]
    for part in PART_NAMES:
        pieces.append(f"<|{part}|>")
        pieces.extend(sign_token_str(part, idx, codebook_size) for idx in token_ids[part])
    return " ".join(pieces)
