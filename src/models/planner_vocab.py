"""Coarse plan vocabulary for the Qwen3.5 sign planner.

The planner only emits semantic (8x) and kinematic (4x) RVQ token ids plus a
duration bucket. Articulatory hand detail is left to Flow-DiT and the
MANO-IK refiner, which is the core "semantic/detail separation" decision in
the finalized SOTA architecture.
"""

from __future__ import annotations

from typing import Dict, List


PLAN_MARKERS = ["<|sign_asl|>", "<|sign_gsl|>", "<|semantic|>", "<|kinematic|>", "<|dur|>"]
PARTS = ["body", "lh", "rh"]
PLAN_LEVELS = ["semantic", "kinematic"]
PLAN_TOKEN_PREFIX = "plan_t"
DURATION_TOKEN_PREFIX = "plan_dur"


def _offsets(
    semantic_size: int,
    kinematic_size: int,
    semantic_levels: int,
    kinematic_levels: int,
) -> Dict[tuple, int]:
    offsets: Dict[tuple, int] = {}
    cursor = 0
    for part in PARTS:
        for level, size, levels in [
            ("semantic", semantic_size, semantic_levels),
            ("kinematic", kinematic_size, kinematic_levels),
        ]:
            for cb in range(levels):
                offsets[(part, level, cb)] = cursor
                cursor += size
    return offsets


def add_plan_tokens(
    tokenizer,
    semantic_size: int,
    kinematic_size: int,
    semantic_levels: int = 2,
    kinematic_levels: int = 2,
) -> int:
    offsets, total = _offsets_and_total(
        semantic_size, kinematic_size, semantic_levels, kinematic_levels
    )
    token_strings = PLAN_MARKERS + [
        f"{PLAN_TOKEN_PREFIX}{i}" for i in range(total)
    ]
    token_strings += [f"{DURATION_TOKEN_PREFIX}{i}" for i in range(33)]
    return tokenizer.add_tokens(token_strings, special_tokens=False)


def _offsets_and_total(
    semantic_size: int,
    kinematic_size: int,
    semantic_levels: int,
    kinematic_levels: int,
):
    offsets = _offsets(
        semantic_size, kinematic_size, semantic_levels, kinematic_levels
    )
    total = 0
    for (part, level, cb), start in offsets.items():
        size = semantic_size if level == "semantic" else kinematic_size
        total = max(total, start + size)
    return offsets, total


def plan_token_str(
    part: str,
    level: str,
    codebook_level: int,
    idx: int,
    semantic_size: int,
    kinematic_size: int,
    semantic_levels: int,
    kinematic_levels: int,
) -> str:
    offsets = _offsets(
        semantic_size, kinematic_size, semantic_levels, kinematic_levels
    )
    return f"{PLAN_TOKEN_PREFIX}{offsets[(part, level, codebook_level)] + idx}"


def format_plan_tokens(
    ids: Dict[str, Dict[str, List[List[int]]]],
    semantic_size: int,
    kinematic_size: int,
    semantic_levels: int,
    kinematic_levels: int,
    language: str = "ASL",
    num_frames: int = 128,
) -> str:
    lang_marker = "<|sign_asl|>" if language.upper() == "ASL" else "<|sign_gsl|>"
    pieces = [
        lang_marker,
        "<|dur|>",
        f"{DURATION_TOKEN_PREFIX}{duration_bucket(num_frames)}",
    ]
    for level, levels in [("semantic", semantic_levels), ("kinematic", kinematic_levels)]:
        pieces.append("<|semantic|>" if level == "semantic" else "<|kinematic|>")
        for part in PARTS:
            pieces.append(f"<|{part}|>")
            codebook_lists = ids[part][level]
            for cb in range(levels):
                for idx in codebook_lists[cb]:
                    pieces.append(
                        plan_token_str(
                            part,
                            level,
                            cb,
                            idx,
                            semantic_size,
                            kinematic_size,
                            semantic_levels,
                            kinematic_levels,
                        )
                    )
    return " ".join(pieces)


def duration_bucket(num_frames: int, max_frames: int = 256) -> int:
    ratio = max(0.0, min(1.0, num_frames / max_frames))
    return int(round(ratio * 32))


def parse_plan_output(
    text: str,
    semantic_size: int,
    kinematic_size: int,
    semantic_levels: int,
    kinematic_levels: int,
) -> Dict[str, object]:
    result: Dict[str, object] = {
        part: {
            "semantic": [[] for _ in range(semantic_levels)],
            "kinematic": [[] for _ in range(kinematic_levels)],
        }
        for part in PARTS
    }
    result["_duration"] = 0
    offsets = _offsets(
        semantic_size, kinematic_size, semantic_levels, kinematic_levels
    )
    current_level = None
    current_part = None
    for tok in text.replace(",", " ").split():
        if tok in ("<|semantic|>", "<|kinematic|>"):
            current_level = tok.strip("<|>")
            current_part = None
            continue
        if tok in {f"<|{part}|>" for part in PARTS}:
            current_part = tok.strip("<|>")
            continue
        if tok.startswith(DURATION_TOKEN_PREFIX) and tok[len(DURATION_TOKEN_PREFIX):].isdigit():
            result["_duration"] = int(tok[len(DURATION_TOKEN_PREFIX):])
            continue
        if (
            current_level is not None
            and current_part is not None
            and tok.startswith(PLAN_TOKEN_PREFIX)
            and tok[len(PLAN_TOKEN_PREFIX):].isdigit()
        ):
            value = int(tok[len(PLAN_TOKEN_PREFIX):])
            for (part, level, cb), start in offsets.items():
                size = semantic_size if level == "semantic" else kinematic_size
                if start <= value < start + size:
                    result[part][level][cb].append(value - start)
                    break
    return result
