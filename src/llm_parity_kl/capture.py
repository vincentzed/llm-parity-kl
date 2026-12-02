"""Capture prefill and step-by-step decode teacher-forced logprobs from an inference server.

Phases:
  A  greedy decode  : flush cache, generate `new_tokens` greedily per prompt (one request at a time)
  B  prefill        : flush cache, prefill prompt + own output, collect last `win` prompt + `new` output logprobs
  B2 prefill repeat : repeat Phase B on the same server to measure intrinsic repeatability
  C  ref prefill    : (when ref provided) flush cache, prefill prompt + ref output
  D  decode TF      : step-by-step decode-mode teacher forcing over fixed reference tokens Y[:decode_tf_steps]
                      (uses ref's Phase A output if provided, else own Phase A output for the reference run).
                      Flushes once per prompt, prefills prompt, then sends prompt + Y[:t] with max_new_tokens=1
                      and no cache flush so prefix caching executes a real decode step at every position t.

Image prompts (SGLang backend): a prompts.json entry may be {"input_ids": [...], "image_data": [...]} instead of a token-ID
list. input_ids hold one image placeholder token per image (the model's chat template renders it) and every request of that
prompt sends the same images, so the server's processor expands them identically in both engines. Prefill windows (B, B2,
C) cover only the output positions of an image prompt: expanded image-pad positions are never compared.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

from .backends import Backend

Prompt = list[int] | dict[str, Any]


def split_prompt(prompt: Prompt) -> tuple[list[int], list[str] | None]:
    """-> (token IDs, images or None) for a plain token-ID list or an {"input_ids", "image_data"} entry."""
    if isinstance(prompt, dict):
        return list(prompt["input_ids"]), list(prompt.get("image_data") or []) or None
    return prompt, None


def _run_prefill(
    backend: Backend,
    prompts: list[list[int]],
    seqs: list[list[int]],
    win: int,
    topk: int,
    images: list[list[str] | None] | None = None,
    offsets: list[int] | None = None,
) -> list[dict[str, Any]]:
    backend.flush_cache()
    out: list[dict[str, Any]] = []
    images = images or [None] * len(prompts)
    offsets = offsets or [0] * len(prompts)
    for p, s, im, off in zip(prompts, seqs, images, offsets):
        w = 0 if im else min(win, len(p))  # image prompt: output positions only
        start = off + len(p) - w  # off = how many tokens the server's image expansion added
        res = backend.generate(s, max_new_tokens=0, logprob_start_len=start, topk=topk, image_data=im)
        n = w + (len(s) - len(p))
        ids = res.input_ids[-n:]
        lps = res.input_lp[-n:]
        tops = res.input_top[-n:]
        if not im and ids and isinstance(ids[0], int) and isinstance(s[-1], int) and ids != s[-n:]:
            raise AssertionError(
                f"prefill logprob window mismatch: got {len(ids)} tokens, expected {n}"
            )
        out.append({"lp": lps, "id": ids, "top": tops})
    return out


def _run_decode_teacher_force(
    backend: Backend,
    prompts: list[list[int]],
    ref_outputs: list[list[Any]],
    steps: int,
    topk: int,
    images: list[list[str] | None] | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for p, y, im in zip(prompts, ref_outputs, images or [None] * len(prompts)):
        m_steps = min(steps, len(y))
        backend.flush_cache()
        tops: list[list[list[Any]]] = []
        forced_ids: list[Any] = []
        forced_lps: list[float | None] = []
        cached: list[int] = []
        ptoks: list[int] = []
        for t in range(m_steps):
            seq = p if t == 0 else (p + y[:t])
            res = backend.generate(seq, max_new_tokens=1, logprob_start_len=-1, topk=topk, image_data=im)
            top_row = res.output_top[0] if res.output_top else []
            tops.append(top_row)
            fid = y[t]
            forced_ids.append(fid)
            top_map = {tid: lp for tid, lp in top_row}
            forced_lps.append(top_map.get(fid))
            cached.append(res.cached_tokens)
            ptoks.append(res.prompt_tokens)
        out.append({
            "top": tops,
            "forced_id": forced_ids,
            "forced_lp": forced_lps,
            "cached_tokens": cached,
            "prompt_tokens": ptoks,
        })
    return out


def capture_run(
    backend: Backend,
    prompts: list[Prompt],
    out_path: str,
    ref_path: str | None = None,
    new_tokens: int = 256,
    win: int = 512,
    topk: int = 50,
    decode_tf_steps: int = 64,
) -> dict[str, Any]:
    """Run all capture phases and write result JSON to `out_path`."""
    t0 = time.time()
    split = [split_prompt(p) for p in prompts]
    prompts = [ids for ids, _ in split]
    images = [im for _, im in split]
    result: dict[str, Any] = {
        "schema_version": 2,
        "backend": backend.name,
        "lens": [len(p) for p in prompts],
        "new": new_tokens,
        "win": win,
        "topk": topk,
        "decode_tf_steps": decode_tf_steps,
    }
    if any(images):
        result["images"] = [len(im or []) for im in images]

    # Phase A: greedy decode (one request at a time for chunk-boundary invariance)
    backend.flush_cache()
    phase_a: list[dict[str, Any]] = []
    offsets: list[int] = []
    for p, im in zip(prompts, images):
        r = backend.generate(p, max_new_tokens=new_tokens, logprob_start_len=-1, topk=topk, image_data=im)
        phase_a.append({"lp": r.output_lp, "id": r.output_ids, "top": r.output_top, "out": r.output_ids})
        offsets.append(r.prompt_tokens - len(p) if im else 0)
    result["A"] = phase_a
    if any(images):
        result["image_token_offsets"] = offsets
    result["tA"] = time.time() - t0

    # Phase B & B2: single-pass prefill + repeatability floor
    own_seqs = [p + r["out"] for p, r in zip(prompts, phase_a)]
    result["B"] = _run_prefill(backend, prompts, own_seqs, win=win, topk=topk, images=images, offsets=offsets)
    result["B2"] = _run_prefill(backend, prompts, own_seqs, win=win, topk=topk, images=images, offsets=offsets)

    ref: dict[str, Any] | None = None
    if ref_path and os.path.exists(ref_path):
        with open(ref_path) as f:
            ref = json.load(f)
        if ref["lens"] != result["lens"]:
            raise ValueError(f"Reference prompt lengths {ref['lens']} != current {result['lens']}")
        result["ref_path"] = ref_path
        ref_seqs = [p + r["out"] for p, r in zip(prompts, ref["A"])]
        if ref.get("images", [0] * len(prompts)) != result.get("images", [0] * len(prompts)):
            raise ValueError("Reference and current prompt sets have different images per prompt")
        result["C"] = _run_prefill(backend, prompts, ref_seqs, win=win, topk=topk, images=images, offsets=offsets)

    # Phase D: step-by-step decode teacher forcing over fixed reference trajectories
    phases = "AB" + ("C" if ref is not None else "")
    if decode_tf_steps > 0:
        t_d = time.time()
        tf_outs = [r["out"] for r in (ref["A"] if ref is not None else phase_a)]
        result["D"] = _run_decode_teacher_force(backend, prompts, tf_outs, steps=decode_tf_steps, topk=topk, images=images)
        result["tD"] = time.time() - t_d
        phases += "D"

    result["phases"] = phases
    result["t"] = time.time() - t0

    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f)
    return result
