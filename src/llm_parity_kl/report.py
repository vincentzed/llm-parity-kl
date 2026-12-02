"""Comparison reporting and noise-floor-calibrated pass/fail gating."""

from __future__ import annotations

import json
import math
import os
from typing import Any

import numpy as np

from .metrics import LONG_CONTEXT_THRESHOLD, position_divergences, self_kit, summarize_arrays


def load_result(path_or_tag: str, kl_dir: str = "kl") -> dict[str, Any]:
    """Load a result JSON from a direct file path or `<kl_dir>/<tag>/result.json`."""
    path = path_or_tag if os.path.exists(path_or_tag) else os.path.join(kl_dir, path_or_tag, "result.json")
    with open(path) as f:
        return json.load(f)


def compare_results(
    ref_name: str,
    ref: dict[str, Any],
    candidates: list[tuple[str, dict[str, Any]]],
    long_threshold: int = LONG_CONTEXT_THRESHOLD,
) -> dict[str, Any]:
    """Compute structured prefill, length/position, and decode-TF comparisons."""
    lens = ref["lens"]
    n_prompts = len(lens)
    long_idx = [i for i, length in enumerate(lens) if length >= long_threshold]
    short_idx = [i for i, length in enumerate(lens) if length < long_threshold]
    topk_ref = ref.get("topk") or next((len(row) for row in ref["B"][0]["top"] if row), 0)

    def _self_stats(r: dict[str, Any]) -> dict[str, float]:
        new, win = r["new"], r["win"]
        sk = float(np.mean([np.mean(self_kit(r["B"][i]["lp"][-new:], r["A"][i]["lp"])) for i in range(n_prompts)]))
        if "B2" in r:
            rep = float(
                np.median(
                    np.concatenate([position_divergences(r["B"][i]["top"][:win], r["B2"][i]["top"][:win])[0] for i in range(n_prompts)])
                )
            )
        else:
            rep = float("nan")
        return {"repeat_fwd_median": rep, "self_kit": sk}

    report: dict[str, Any] = {
        "reference": {
            "name": ref_name,
            "prompts": n_prompts,
            "long_prompts": len(long_idx),
            "short_prompts": len(short_idx),
            "win": ref["win"],
            "topk": topk_ref,
            "has_decode_tf": "D" in ref and len(ref["D"]) == n_prompts,
            **_self_stats(ref),
        },
        "candidates": [],
    }

    has_d_ref = report["reference"]["has_decode_tf"]

    images = ref.get("images") or [0] * n_prompts

    def _prefill_rows(cand: dict[str, Any], i: int, win: int) -> tuple[list[Any], list[Any]]:
        # An image prompt's prefill window holds only output positions. Each engine's own output (B) differs, so compare
        # the reference's B with the candidate's prefill of the reference output (C): the same tokens at every position.
        if images[i] and "C" in cand:
            return ref["B"][i]["top"], cand["C"][i]["top"]
        return ref["B"][i]["top"][:win], cand["B"][i]["top"][:win]

    for name, cand in candidates:
        win = min(ref["win"], cand["win"])
        per_p = [position_divergences(*_prefill_rows(cand, i, win)) for i in range(n_prompts)]
        prefill_summary = summarize_arrays(
            np.concatenate([x[0] for x in per_p]),
            np.concatenate([x[1] for x in per_p]),
            np.concatenate([x[2] for x in per_p]),
            np.concatenate([x[3] for x in per_p]),
        )

        # Length & position splits on prefill window
        sh = np.concatenate([per_p[i][0] for i in short_idx]) if short_idx else np.array([])
        lg = np.concatenate([per_p[i][0] for i in long_idx]) if long_idx else np.array([])
        h1 = np.concatenate([per_p[i][0][: len(per_p[i][0]) // 2] for i in range(n_prompts)])
        h2 = np.concatenate([per_p[i][0][len(per_p[i][0]) // 2 :] for i in range(n_prompts)])
        breakdown = {
            "short_mean": float(sh.mean()) if len(sh) else float("nan"),
            "short_p99": float(np.percentile(sh, 99)) if len(sh) else float("nan"),
            "long_mean": float(lg.mean()) if len(lg) else float("nan"),
            "long_p99": float(np.percentile(lg, 99)) if len(lg) else float("nan"),
            "long_max": float(lg.max()) if len(lg) else float("nan"),
            "first_half_mean": float(h1.mean()) if len(h1) else float("nan"),
            "second_half_mean": float(h2.mean()) if len(h2) else float("nan"),
        }

        decode_tf: dict[str, Any] | None = None
        legacy_decode: dict[str, Any] | None = None
        if has_d_ref and "D" in cand and len(cand["D"]) == n_prompts:
            d_per_p = []
            uncached_all: list[int] = []
            hit_steps, total_steps = 0, 0
            for i in range(n_prompts):
                rd, td = ref["D"][i], cand["D"][i]
                m = min(len(rd["top"]), len(td["top"]))
                if rd["forced_id"][:m] != td["forced_id"][:m]:
                    raise ValueError(f"Phase D forced token mismatch on {name} prompt {i}")
                d_per_p.append(position_divergences(rd["top"][:m], td["top"][:m]))
                for t in range(1, m):
                    pt = td["prompt_tokens"][t]
                    ct = td["cached_tokens"][t]
                    uncached_all.append(pt - ct)
                    total_steps += 1
                    if ct > 0:
                        hit_steps += 1
            ds = summarize_arrays(
                np.concatenate([x[0] for x in d_per_p]),
                np.concatenate([x[1] for x in d_per_p]),
                np.concatenate([x[2] for x in d_per_p]),
                np.concatenate([x[3] for x in d_per_p]),
            )
            e1 = float(np.concatenate([x[0][: len(x[0]) // 2] for x in d_per_p]).mean())
            e2 = float(np.concatenate([x[0][len(x[0]) // 2 :] for x in d_per_p]).mean())
            decode_tf = {
                **ds,
                "early_mean": e1,
                "late_mean": e2,
                "cache_hit_pct": 100.0 * hit_steps / max(1, total_steps),
                "median_uncached_tokens": float(np.median(uncached_all)) if uncached_all else float("nan"),
            }
        else:
            new = min(ref["new"], cand["new"])
            fs, rs, js, fls = [], [], [], []
            same = 0
            for i in range(n_prompts):
                a_ref, a_test = ref["A"][i], cand["A"][i]
                n_match = 0
                while n_match < new and a_ref["out"][n_match] == a_test["out"][n_match]:
                    n_match += 1
                same += n_match
                m = min(n_match + 1, new)
                f, rv, j, fl = position_divergences(a_ref["top"][:m], a_test["top"][:m])
                fs.append(f)
                rs.append(rv)
                js.append(j)
                fls.append(fl)
            legacy_decode = {
                **summarize_arrays(np.concatenate(fs), np.concatenate(rs), np.concatenate(js), np.concatenate(fls)),
                "same_greedy_tokens": same,
                "total_greedy_tokens": n_prompts * new,
            }

        report["candidates"].append({
            "name": name,
            **_self_stats(cand),
            "prefill": prefill_summary,
            "breakdown": breakdown,
            "decode_tf": decode_tf,
            "legacy_decode": legacy_decode,
        })

    return report


def format_report(report: dict[str, Any]) -> str:
    """Format a comparison report into concise, human- and agent-readable plain text."""
    ref = report["reference"]
    cands = report["candidates"]
    out: list[str] = []
    out.append(
        f"Reference: {ref['name']} | {ref['prompts']} prompts "
        f"({ref['long_prompts']} long >=10k, {ref['short_prompts']} short <10k) "
        f"| win={ref['win']} ({ref['prompts'] * ref['win']} prefill pos) "
        f"| topk={ref['topk']} (union + tail bucket)"
    )

    out.append("\n=== 1. PREFILL TEACHER-FORCED (last WIN prompt tokens; unclipped Fwd/Rev KL & JSD) ===")
    out.append(
        f"{'config':20s} {'repeat':>8s} {'selfkit':>8s} | "
        f"{'fwd med':>9s} {'fwd mean':>9s} {'fwd p99':>9s} {'fwd max':>9s} | "
        f"{'rev mean':>9s} {'jsd mean':>9s} {'top1diff':>8s}"
    )
    out.append(f"{ref['name']:20s} {ref['repeat_fwd_median']:8.5f} {ref['self_kit']:8.5f} |")
    for c in cands:
        p = c["prefill"]
        out.append(
            f"{c['name']:20s} {c['repeat_fwd_median']:8.5f} {c['self_kit']:8.5f} | "
            f"{p['fwd_median']:9.5f} {p['fwd_mean']:9.5f} {p['fwd_p99']:9.5f} {p['fwd_max']:9.4f} | "
            f"{p['rev_mean']:9.5f} {p['jsd_mean']:9.5f} {p['top1_diff_pct']:7.2f}%"
        )

    if cands:
        out.append("\n=== 2. LENGTH & POSITION BREAKDOWN (Prefill Fwd KL: short <10k vs long >=10k, early vs late) ===")
        out.append(
            f"{'config':20s} | {'short mean':>10s} {'short p99':>10s} | "
            f"{'long mean':>10s} {'long p99':>10s} {'long max':>9s} | {'1st half':>9s} {'2nd half':>9s}"
        )
        for c in cands:
            b = c["breakdown"]
            out.append(
                f"{c['name']:20s} | {b['short_mean']:10.5f} {b['short_p99']:10.5f} | "
                f"{b['long_mean']:10.5f} {b['long_p99']:10.5f} {b['long_max']:9.4f} | "
                f"{b['first_half_mean']:9.5f} {b['second_half_mean']:9.5f}"
            )

        d_cands = [c for c in cands if c["decode_tf"] is not None]
        if d_cands:
            out.append("\n=== 3. DECODE-MODE TEACHER-FORCED (Phase D: step-by-step over ref trajectory) ===")
            out.append(
                f"{'config':20s} | {'fwd med':>9s} {'fwd mean':>9s} {'fwd p99':>9s} {'fwd max':>9s} | "
                f"{'rev mean':>9s} {'jsd mean':>9s} {'top1diff':>8s} | {'early':>8s} {'late':>8s} | "
                f"{'cache_hit':>9s} {'med_unc':>7s}"
            )
            for c in d_cands:
                d = c["decode_tf"]
                out.append(
                    f"{c['name']:20s} | {d['fwd_median']:9.5f} {d['fwd_mean']:9.5f} "
                    f"{d['fwd_p99']:9.5f} {d['fwd_max']:9.4f} | "
                    f"{d['rev_mean']:9.5f} {d['jsd_mean']:9.5f} {d['top1_diff_pct']:7.2f}% | "
                    f"{d['early_mean']:8.5f} {d['late_mean']:8.5f} | "
                    f"{d['cache_hit_pct']:8.1f}% {d['median_uncached_tokens']:7.1f}"
                )
        else:
            out.append("\n=== 3. DECODE (legacy greedy common-prefix; capture with Phase D for decode-TF) ===")
            out.append(
                f"{'config':20s} | {'fwd med':>9s} {'fwd mean':>9s} {'fwd p99':>9s} {'fwd max':>9s} | "
                f"{'jsd mean':>9s} | {'same greedy tokens':>18s}"
            )
            for c in cands:
                d = c["legacy_decode"]
                out.append(
                    f"{c['name']:20s} | {d['fwd_median']:9.5f} {d['fwd_mean']:9.5f} "
                    f"{d['fwd_p99']:9.5f} {d['fwd_max']:9.4f} | {d['jsd_mean']:9.5f} | "
                    f"{d['same_greedy_tokens']:9d} / {d['total_greedy_tokens']}"
                )
    return "\n".join(out)


def evaluate_gate(
    report: dict[str, Any],
    max_ratio: float = 1.35,
    abs_floor_kl: float = 0.005,
    abs_floor_jsd: float = 0.002,
    max_top1_excess_pct: float = 1.5,
    require_decode_tf: bool = False,
) -> tuple[bool, list[str]]:
    """Gate candidate(s) against the first candidate (treated as the measured noise-floor repeat).

    A check passes when `cand_val <= max(floor_val * max_ratio, floor_val + abs_floor)`.
    """
    cands = report["candidates"]
    if len(cands) < 2:
        raise ValueError("gate requires at least 2 candidates: <noise_repeat> <candidate...>")
    floor = cands[0]
    failures: list[str] = []

    for c in cands[1:]:
        name = c["name"]
        # Prefill checks
        pf, pc = floor["prefill"], c["prefill"]
        for key, abs_tol in (("fwd_median", abs_floor_kl), ("fwd_mean", abs_floor_kl), ("jsd_mean", abs_floor_jsd)):
            limit = max(pf[key] * max_ratio, pf[key] + abs_tol)
            if pc[key] > limit:
                failures.append(f"{name}: prefill {key}={pc[key]:.5f} > limit {limit:.5f} (floor={pf[key]:.5f})")
        top1_lim = pf["top1_diff_pct"] + max_top1_excess_pct
        if pc["top1_diff_pct"] > top1_lim:
            failures.append(
                f"{name}: prefill top1_diff={pc['top1_diff_pct']:.2f}% > limit {top1_lim:.2f}% "
                f"(floor={pf['top1_diff_pct']:.2f}%)"
            )

        # Decode-TF checks (primary signal when Phase D exists)
        df, dc = floor["decode_tf"], c["decode_tf"]
        if df is not None and dc is not None:
            for key, abs_tol in (
                ("fwd_median", abs_floor_kl),
                ("fwd_mean", abs_floor_kl),
                ("fwd_p99", abs_floor_kl * 4),
                ("jsd_mean", abs_floor_jsd),
            ):
                limit = max(df[key] * max_ratio, df[key] + abs_tol)
                if dc[key] > limit:
                    failures.append(f"{name}: decode_tf {key}={dc[key]:.5f} > limit {limit:.5f} (floor={df[key]:.5f})")
            d_top1_lim = df["top1_diff_pct"] + max_top1_excess_pct
            if dc["top1_diff_pct"] > d_top1_lim:
                failures.append(
                    f"{name}: decode_tf top1_diff={dc['top1_diff_pct']:.2f}% > limit {d_top1_lim:.2f}% "
                    f"(floor={df['top1_diff_pct']:.2f}%)"
                )
            if math.isnan(dc["cache_hit_pct"]) or dc["cache_hit_pct"] < 50.0:
                failures.append(
                    f"{name}: decode_tf cache_hit={dc['cache_hit_pct']:.1f}% < 50% (prefix cache not hitting)"
                )
        elif require_decode_tf:
            failures.append(f"{name}: Phase D decode teacher forcing missing (--require-decode-tf)")

    return len(failures) == 0, failures
