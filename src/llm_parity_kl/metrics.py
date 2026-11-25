"""KL divergence and JSD computation over union top-K distributions with a lumped tail bucket."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

EPS = 1e-12
LONG_CONTEXT_THRESHOLD = 10_000


def self_kit(prefill_lps: Sequence[float | None], decode_lps: Sequence[float | None]) -> np.ndarray:
    """SGLang KL-kit 1-token divergence: mean((exp(d) - 1) - d) with d clipped to [-2, 2]."""
    diffs = [u - v for u, v in zip(prefill_lps, decode_lps) if u is not None and v is not None]
    if not diffs:
        return np.asarray([0.0], dtype=np.float64)
    d = np.clip(np.asarray(diffs, dtype=np.float64), -2.0, 2.0)
    return (np.exp(d) - 1.0) - d


def build_union_distributions(
    ref_row: Sequence[Sequence[Any]],
    test_row: Sequence[Sequence[Any]],
) -> tuple[np.ndarray, np.ndarray]:
    """Build normalized FP64 probability vectors (p, q) over union(topK_ref, topK_test) + tail bucket."""
    p_map = {tid: float(np.exp(lp)) for tid, lp in ref_row}
    q_map = {tid: float(np.exp(lp)) for tid, lp in test_row}

    sp = sum(p_map.values())
    if sp > 1.0 - EPS:
        scale = (1.0 - EPS) / sp
        p_map = {k: v * scale for k, v in p_map.items()}
        sp = 1.0 - EPS
    sq = sum(q_map.values())
    if sq > 1.0 - EPS:
        scale = (1.0 - EPS) / sq
        q_map = {k: v * scale for k, v in q_map.items()}
        sq = 1.0 - EPS

    union_keys = list(p_map.keys())
    seen = set(union_keys)
    for k in q_map:
        if k not in seen:
            union_keys.append(k)
            seen.add(k)

    rem_p = max(EPS, 1.0 - sp)
    rem_q = max(EPS, 1.0 - sq)
    floor_p = min(p_map.values()) if p_map else EPS
    floor_q = min(q_map.values()) if q_map else EPS
    miss_p = sum(1 for k in union_keys if k not in p_map)
    miss_q = sum(1 for k in union_keys if k not in q_map)

    fill_p = max(EPS, min(floor_p, 0.5 * rem_p / miss_p)) if miss_p else EPS
    fill_q = max(EPS, min(floor_q, 0.5 * rem_q / miss_q)) if miss_q else EPS

    p_vals = [p_map.get(k, fill_p) for k in union_keys]
    q_vals = [q_map.get(k, fill_q) for k in union_keys]
    p_vals.append(max(EPS, rem_p - fill_p * miss_p))
    q_vals.append(max(EPS, rem_q - fill_q * miss_q))

    p = np.asarray(p_vals, dtype=np.float64)
    q = np.asarray(q_vals, dtype=np.float64)
    p /= p.sum()
    q /= q.sum()
    return p, q


def position_divergences(
    ref_rows: Sequence[Sequence[Sequence[Any]]],
    test_rows: Sequence[Sequence[Sequence[Any]]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-position (forward_kl, reverse_kl, jsd, top1_flip) arrays."""
    fwd: list[float] = []
    rev: list[float] = []
    jsd: list[float] = []
    flips: list[bool] = []
    for r, t in zip(ref_rows, test_rows):
        if not r or not t:
            continue
        p, q = build_union_distributions(r, t)
        m = 0.5 * (p + q)
        log_p = np.log(p)
        log_q = np.log(q)
        log_m = np.log(m)
        fwd.append(max(0.0, float(np.sum(p * (log_p - log_q)))))
        rev.append(max(0.0, float(np.sum(q * (log_q - log_p)))))
        jsd.append(
            max(
                0.0,
                0.5 * float(np.sum(p * (log_p - log_m))) + 0.5 * float(np.sum(q * (log_q - log_m))),
            )
        )
        flips.append(max(r, key=lambda x: x[1])[0] != max(t, key=lambda x: x[1])[0])
    return (
        np.asarray(fwd, dtype=np.float64),
        np.asarray(rev, dtype=np.float64),
        np.asarray(jsd, dtype=np.float64),
        np.asarray(flips, dtype=np.float64),
    )


def summarize_arrays(
    fwd: np.ndarray,
    rev: np.ndarray,
    jsd: np.ndarray,
    flips: np.ndarray,
) -> dict[str, float | int]:
    """Aggregate per-position divergences into unclipped summary stats."""
    if len(fwd) == 0:
        return {
            "n": 0,
            "fwd_median": float("nan"),
            "fwd_mean": float("nan"),
            "fwd_p99": float("nan"),
            "fwd_max": float("nan"),
            "rev_mean": float("nan"),
            "jsd_mean": float("nan"),
            "top1_diff_pct": float("nan"),
        }
    return {
        "n": len(fwd),
        "fwd_median": float(np.median(fwd)),
        "fwd_mean": float(np.mean(fwd)),
        "fwd_p99": float(np.percentile(fwd, 99)),
        "fwd_max": float(np.max(fwd)),
        "rev_mean": float(np.mean(rev)),
        "jsd_mean": float(np.mean(jsd)),
        "top1_diff_pct": 100.0 * float(np.mean(flips)),
    }
