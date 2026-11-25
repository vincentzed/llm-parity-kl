"""Build fixed, reproducible short + long token-ID prompt sets for KL parity checks."""

from __future__ import annotations

import json
import os
import random
from typing import Any


def build_prompts_from_texts(
    texts: list[str],
    tokenizer: Any,
    long_count: int = 8,
    short_count: int = 8,
    long_min: int = 12_000,
    long_max: int = 32_000,
    short_min: int = 1_500,
    short_max: int = 4_500,
    seed: int = 35,
) -> list[list[int]]:
    """Tokenize texts and select a deterministic mix of long and short token-ID sequences."""
    rng = random.Random(seed)
    shuffled = list(texts)
    rng.shuffle(shuffled)

    long_ids: list[list[int]] = []
    short_ids: list[list[int]] = []

    for text in shuffled:
        if len(long_ids) >= long_count and len(short_ids) >= short_count:
            break
        ids = tokenizer.encode(text, add_special_tokens=True)
        if len(long_ids) < long_count and len(ids) >= long_min:
            long_ids.append(ids[:long_max])
        elif len(short_ids) < short_count and len(ids) >= short_min:
            short_ids.append(ids[:short_max])

    return long_ids + short_ids


def load_texts_from_jsonl(path: str, field: str = "text") -> list[str]:
    texts: list[str] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            val = obj.get(field) if isinstance(obj, dict) else obj
            if isinstance(val, str) and val:
                texts.append(val)
    return texts


def save_prompts(prompts: list[list[int]], out_path: str) -> None:
    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(prompts, f)
