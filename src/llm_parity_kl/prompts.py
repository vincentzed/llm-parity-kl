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


def image_data_url(image: Any) -> str:
    """A PIL image -> PNG data URL (what SGLang's image_data accepts)."""
    import base64
    import io

    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def build_mm_prompts(
    rows: Any,
    tokenizer: Any,
    count: int = 8,
    multi: int = 2,
    image_fields: tuple[str, ...] = ("image_1", "image_2", "image_3", "image_4", "image_5", "image_6", "image_7"),
    text_fields: tuple[str, ...] = ("question", "options"),
    seed: int = 35,
) -> list[dict[str, Any]]:
    """Pick `count` image prompts (`multi` of them with 2+ images) deterministically and render each through the model's
    chat template: one image placeholder per image, then the text. -> [{"input_ids", "image_data"}]."""
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    singles: list[dict[str, Any]] = []
    multis: list[dict[str, Any]] = []
    for i in order:
        if len(singles) >= count - multi and len(multis) >= multi:
            break
        row = rows[i]
        imgs = [row[f] for f in image_fields if row.get(f) is not None]
        bucket, cap = (multis, multi) if len(imgs) > 1 else (singles, count - multi)
        if not imgs or len(bucket) >= cap:
            continue
        text = "\n".join(str(row[f]) for f in text_fields if row.get(f))
        msgs = [{"role": "user", "content": [*({"type": "image"} for _ in imgs), {"type": "text", "text": text}]}]
        rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        bucket.append({"input_ids": tokenizer.encode(rendered, add_special_tokens=False),
                       "image_data": [image_data_url(im) for im in imgs]})
    return singles + multis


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


def save_prompts(prompts: list[Any], out_path: str) -> None:
    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(prompts, f)
