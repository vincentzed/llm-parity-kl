"""Unit and end-to-end tests for llm-parity-kl."""

from __future__ import annotations

import http.server
import json
import math
import threading
from pathlib import Path

import numpy as np
import pytest

from llm_parity_kl.backends import OpenAIBackend, SGLangBackend
from llm_parity_kl.capture import capture_run
from llm_parity_kl.cli import main as cli_main
from llm_parity_kl.metrics import build_union_distributions, position_divergences, self_kit
from llm_parity_kl.prompts import build_mm_prompts, build_prompts_from_texts
from llm_parity_kl.report import compare_results, evaluate_gate, format_report


def _softmax_logprobs(logits: list[float]) -> list[float]:
    arr = np.asarray(logits, dtype=np.float64)
    arr = arr - np.max(arr)
    log_z = float(np.log(np.sum(np.exp(arr))))
    return [float(x - log_z) for x in arr]


def test_identical_distributions_have_zero_divergence() -> None:
    lps = _softmax_logprobs([3.0, 2.0, 1.0, 0.0, -1.0])
    row = [[i, lp] for i, lp in enumerate(lps)]
    fwd, rev, jsd, flips = position_divergences([row, row], [row, row])
    assert np.allclose(fwd, 0.0, atol=1e-12)
    assert np.allclose(rev, 0.0, atol=1e-12)
    assert np.allclose(jsd, 0.0, atol=1e-12)
    assert np.all(flips == 0.0)


def test_union_tail_bucket_exact_analytical_kl_and_asymmetry() -> None:
    # Full 3-token support sums to 0.90, leaving 0.10 in the tail bucket
    p_probs = [0.5, 0.3, 0.1]
    q_probs = [0.2, 0.5, 0.2]
    ref_row = [[i, math.log(p)] for i, p in enumerate(p_probs)]
    test_row = [[i, math.log(q)] for i, q in enumerate(q_probs)]

    p, q = build_union_distributions(ref_row, test_row)
    assert math.isclose(float(p.sum()), 1.0, abs_tol=1e-12)
    assert math.isclose(float(q.sum()), 1.0, abs_tol=1e-12)
    assert len(p) == 4  # 3 union tokens + 1 tail bucket

    expected_fwd = sum(pi * math.log(pi / qi) for pi, qi in zip(p_probs + [0.1], q_probs + [0.1]))
    expected_rev = sum(qi * math.log(qi / pi) for pi, qi in zip(p_probs + [0.1], q_probs + [0.1]))
    fwd, rev, jsd, flips = position_divergences([ref_row], [test_row])
    assert math.isclose(float(fwd[0]), expected_fwd, rel_tol=1e-6)
    assert math.isclose(float(rev[0]), expected_rev, rel_tol=1e-6)
    assert not math.isclose(float(fwd[0]), float(rev[0]), rel_tol=1e-2)
    assert 0.0 < float(jsd[0]) < math.log(2.0)
    assert float(flips[0]) == 1.0


def test_missing_union_token_stays_finite_and_penalized() -> None:
    ref_row = [[1, math.log(0.7)], [2, math.log(0.2)]]
    test_row = [[2, math.log(0.7)], [3, math.log(0.2)]]
    fwd, rev, jsd, flips = position_divergences([ref_row], [test_row])
    assert np.isfinite(fwd[0]) and fwd[0] > 0.5
    assert np.isfinite(rev[0]) and rev[0] > 0.5
    assert 0.0 < float(jsd[0]) <= math.log(2.0)
    assert float(flips[0]) == 1.0


def test_self_kit_zero_on_exact_match() -> None:
    vals = self_kit([-0.5, -1.2, None], [-0.5, -1.2, -0.3])
    assert np.allclose(vals, 0.0, atol=1e-12)


def test_prompt_builder_selects_short_and_long_deterministically() -> None:
    class FakeTokenizer:
        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            return [ord(c) for c in text]

    texts = ["a" * 50, "b" * 60, "c" * 15, "d" * 18, "e" * 5]
    p1 = build_prompts_from_texts(
        texts, FakeTokenizer(), long_count=2, short_count=2, long_min=40, long_max=45, short_min=10, short_max=20, seed=7
    )
    p2 = build_prompts_from_texts(
        texts, FakeTokenizer(), long_count=2, short_count=2, long_min=40, long_max=45, short_min=10, short_max=20, seed=7
    )
    assert p1 == p2
    assert [len(x) for x in p1] == [45, 45, 15, 18] or [len(x) for x in p1] == [45, 45, 18, 15]


IMG_TOKEN, IMG_PAD = 7, 4


def _start_mock_sglang(noise: float = 0.0) -> http.server.HTTPServer:
    cache: set[tuple[int, ...]] = set()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers.get("content-length", 0)))
            if self.path.startswith("/flush_cache"):
                cache.clear()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")
                return
            req = json.loads(raw)
            ids = req["input_ids"]
            imgs = req.get("image_data") or []
            if imgs:  # like SGLang: each placeholder (id 7) becomes IMG_PAD pad tokens keyed on the image
                assert ids.count(IMG_TOKEN) == len(imgs), "one placeholder per image"
                it = iter(imgs)
                ids = [x for t in ids for x in ([1000 + sum(map(ord, next(it))) % 50] * IMG_PAD if t == IMG_TOKEN else [t])]
            new = req["sampling_params"]["max_new_tokens"]
            k = req.get("top_logprobs_num", 10)

            hit = 0
            for length in range(len(ids), 0, -1):
                if tuple(ids[:length]) in cache:
                    hit = length
                    break
            for length in range(1, len(ids) + 1):
                cache.add(tuple(ids[:length]))

            def dist(pos: int) -> list[list[float | int | None]]:
                logits = [3.0 - 0.55 * j + (noise if j == 1 else 0.0) for j in range(min(k, 8))]
                lps = _softmax_logprobs(logits)
                return [[lps[j], 100 + ((pos + j) % 60), None] for j in range(len(lps))]

            if new == 0:
                start = req.get("logprob_start_len", 0)
                in_lps = [[None if idx == 0 else -0.4, tid, None] for idx, tid in enumerate(ids)]
                in_tops = [dist(idx) for idx in range(len(ids))]
                resp = {
                    "meta_info": {
                        "input_token_logprobs": in_lps[start:],
                        "input_top_logprobs": in_tops[start:],
                        "prompt_tokens": len(ids),
                        "cached_tokens": hit,
                    }
                }
            else:
                out_ids = [100 + ((len(ids) + t) % 60) for t in range(new)]
                out_tops = [dist(len(ids) + t) for t in range(new)]
                out_lps = [[out_tops[t][0][0], out_ids[t], None] for t in range(new)]
                resp = {
                    "output_ids": out_ids,
                    "meta_info": {
                        "output_token_logprobs": out_lps,
                        "output_top_logprobs": out_tops,
                        "prompt_tokens": len(ids),
                        "cached_tokens": hit,
                    },
                }
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(resp).encode())

        def log_message(self, *args: object) -> None:
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _start_mock_openai(noise: float = 0.0) -> http.server.HTTPServer:
    cache: set[tuple[int, ...]] = set()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            raw = self.rfile.read(int(self.headers.get("content-length", 0)))
            if self.path.startswith("/reset_prefix_cache"):
                cache.clear()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")
                return
            req = json.loads(raw)
            ids = req["prompt"]
            new = req["max_tokens"]
            k = req.get("logprobs", 8)
            name = (lambda t: f"token_id:{t}") if req.get("return_tokens_as_token_ids") else (lambda t: f"tok_{t}")

            hit = 0
            for length in range(len(ids), 0, -1):
                if tuple(ids[:length]) in cache:
                    hit = length
                    break
            for length in range(1, len(ids) + 1):
                cache.add(tuple(ids[:length]))

            def dist_dict(pos: int) -> dict[str, float]:
                logits = [3.0 - 0.55 * j + (noise if j == 1 else 0.0) for j in range(min(k, 8))]
                lps = _softmax_logprobs(logits)
                return {name(100 + ((pos + j) % 60)): lps[j] for j in range(len(lps))}

            if req.get("echo"):
                top_lps = [dist_dict(idx) for idx in range(len(ids))]
                tok_lps = [None if idx == 0 else -0.4 for idx in range(len(ids))]
                resp = {
                    "choices": [{"logprobs": {"tokens": [name(x) for x in ids], "token_logprobs": tok_lps, "top_logprobs": top_lps}}],
                    "usage": {"prompt_tokens": len(ids), "prompt_tokens_details": {"cached_tokens": hit}},
                }
            else:
                out_ids = [100 + ((len(ids) + t) % 60) for t in range(new)]
                top_lps = [dist_dict(len(ids) + t) for t in range(new)]
                tok_lps = [next(iter(d.values())) for d in top_lps]
                resp = {
                    "choices": [
                        {
                            "logprobs": {"tokens": [name(x) for x in out_ids], "token_logprobs": tok_lps, "top_logprobs": top_lps},
                        }
                    ],
                    "usage": {"prompt_tokens": len(ids), "prompt_tokens_details": {"cached_tokens": hit}},
                }
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(resp).encode())

        def log_message(self, *args: object) -> None:
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_sglang_e2e_capture_compare_and_gate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    s_ref = _start_mock_sglang(0.0)
    s_clean = _start_mock_sglang(0.02)
    s_bad = _start_mock_sglang(1.2)
    try:
        prompts = [list(range(1, 21)), list(range(50, 70))]
        pfile = tmp_path / "prompts.json"
        pfile.write_text(json.dumps(prompts))

        ref_p = tmp_path / "main.json"
        rep_p = tmp_path / "main_r2.json"
        clean_p = tmp_path / "clean.json"
        bad_p = tmp_path / "bad.json"

        capture_run(SGLangBackend(f"http://127.0.0.1:{s_ref.server_address[1]}"), prompts, str(ref_p), new_tokens=6, win=6, topk=8, decode_tf_steps=5)
        capture_run(SGLangBackend(f"http://127.0.0.1:{s_ref.server_address[1]}"), prompts, str(rep_p), ref_path=str(ref_p), new_tokens=6, win=6, topk=8, decode_tf_steps=5)
        capture_run(SGLangBackend(f"http://127.0.0.1:{s_clean.server_address[1]}"), prompts, str(clean_p), ref_path=str(ref_p), new_tokens=6, win=6, topk=8, decode_tf_steps=5)
        capture_run(SGLangBackend(f"http://127.0.0.1:{s_bad.server_address[1]}"), prompts, str(bad_p), ref_path=str(ref_p), new_tokens=6, win=6, topk=8, decode_tf_steps=5)

        rep_clean = compare_results("main", json.loads(ref_p.read_text()), [("main_r2", json.loads(rep_p.read_text())), ("clean", json.loads(clean_p.read_text()))])
        ok, failures = evaluate_gate(rep_clean, require_decode_tf=True)
        assert ok, failures
        assert rep_clean["candidates"][1]["decode_tf"]["cache_hit_pct"] == 100.0
        assert rep_clean["candidates"][1]["decode_tf"]["median_uncached_tokens"] == 1.0

        text = format_report(rep_clean)
        assert "DECODE-MODE TEACHER-FORCED" in text

        # CLI gate passes on clean and fails on bad
        with pytest.raises(SystemExit) as e_ok:
            cli_main(["gate", "--require-decode-tf", str(ref_p), str(rep_p), str(clean_p)])
        assert e_ok.value.code == 0

        capsys.readouterr()
        with pytest.raises(SystemExit) as e_fail:
            cli_main(["gate", "--require-decode-tf", "--json", str(ref_p), str(rep_p), str(bad_p)])
        assert e_fail.value.code == 1
        payload = json.loads(capsys.readouterr().out)
        assert payload["passed"] is False
        assert len(payload["failures"]) >= 1
    finally:
        s_ref.shutdown()
        s_clean.shutdown()
        s_bad.shutdown()


def test_openai_backend_e2e_capture_and_compare(tmp_path: Path) -> None:
    s_ref = _start_mock_openai(0.0)
    s_noisy = _start_mock_openai(0.6)
    try:
        prompts = [list(range(1, 16)), list(range(30, 45))]
        ref_p = tmp_path / "oai_ref.json"
        cand_p = tmp_path / "oai_cand.json"

        capture_run(OpenAIBackend(f"http://127.0.0.1:{s_ref.server_address[1]}", model="test-model"), prompts, str(ref_p), new_tokens=5, win=5, topk=8, decode_tf_steps=4)
        capture_run(OpenAIBackend(f"http://127.0.0.1:{s_noisy.server_address[1]}", model="test-model"), prompts, str(cand_p), ref_path=str(ref_p), new_tokens=5, win=5, topk=8, decode_tf_steps=4)

        rep = compare_results("ref", json.loads(ref_p.read_text()), [("noisy", json.loads(cand_p.read_text()))])
        d = rep["candidates"][0]["decode_tf"]
        assert d is not None
        assert d["fwd_mean"] > 0.02
        assert d["cache_hit_pct"] == 100.0
    finally:
        s_ref.shutdown()
        s_noisy.shutdown()


def test_sglang_image_prompts_capture_and_gate(tmp_path: Path) -> None:
    s_ref, s_clean, s_bad = _start_mock_sglang(0.0), _start_mock_sglang(0.02), _start_mock_sglang(1.2)
    try:
        prompts = [
            {"input_ids": [1, IMG_TOKEN, 2, 3, 4, 5], "image_data": ["data:image/png;base64,AAA"]},
            {"input_ids": [1, IMG_TOKEN, IMG_TOKEN, 8, 9, 10], "image_data": ["data:image/png;base64,BBB", "data:image/png;base64,CC"]},
            list(range(50, 70)),  # text prompts can sit in the same file
        ]
        paths = {n: tmp_path / f"{n}.json" for n in ("ref", "rep", "clean", "bad")}
        kw = {"new_tokens": 6, "win": 6, "topk": 8, "decode_tf_steps": 5}
        capture_run(SGLangBackend(f"http://127.0.0.1:{s_ref.server_address[1]}"), prompts, str(paths["ref"]), **kw)
        for name, srv in (("rep", s_ref), ("clean", s_clean), ("bad", s_bad)):
            capture_run(SGLangBackend(f"http://127.0.0.1:{srv.server_address[1]}"), prompts, str(paths[name]), ref_path=str(paths["ref"]), **kw)
        ref = json.loads(paths["ref"].read_text())
        assert ref["images"] == [1, 2, 0]
        assert ref["image_token_offsets"] == [IMG_PAD - 1, 2 * (IMG_PAD - 1), 0]
        assert ref["lens"] == [6, 6, 20]
        assert [len(b["top"]) for b in ref["B"]] == [6, 6, 12]  # image prompts: output positions only
        load = lambda n: json.loads(paths[n].read_text())
        rep_clean = compare_results("ref", ref, [("rep", load("rep")), ("clean", load("clean"))])
        ok, failures = evaluate_gate(rep_clean, require_decode_tf=True)
        assert ok, failures
        assert rep_clean["candidates"][1]["decode_tf"]["cache_hit_pct"] == 100.0
        ok_bad, _ = evaluate_gate(compare_results("ref", ref, [("rep", load("rep")), ("bad", load("bad"))]), require_decode_tf=True)
        assert not ok_bad
        # an engine that writes different text must not fail the image prefill check by itself
        clean = rep_clean["candidates"][1]["prefill"]
        assert clean["fwd_mean"] < 0.05, clean
    finally:
        for srv in (s_ref, s_clean, s_bad):
            srv.shutdown()


def test_reference_with_other_images_is_rejected(tmp_path: Path) -> None:
    srv = _start_mock_sglang(0.0)
    try:
        b = SGLangBackend(f"http://127.0.0.1:{srv.server_address[1]}")
        ref_p = tmp_path / "ref.json"
        capture_run(b, [{"input_ids": [1, IMG_TOKEN, 2], "image_data": ["x"]}], str(ref_p), new_tokens=3, win=3, topk=8, decode_tf_steps=2)
        with pytest.raises(ValueError, match="images"):
            capture_run(b, [[1, IMG_TOKEN, 2]], str(tmp_path / "c.json"), ref_path=str(ref_p), new_tokens=3, win=3, topk=8, decode_tf_steps=2)
    finally:
        srv.shutdown()


def test_openai_backend_refuses_images() -> None:
    with pytest.raises(ValueError, match="--backend sglang"):
        OpenAIBackend("http://127.0.0.1:9", model="m").generate([1, 7], 1, -1, 8, image_data=["x"])


def test_mm_prompt_builder_renders_placeholders_deterministically() -> None:
    class FakeImage:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def convert(self, mode: str) -> FakeImage:
            return self

        def save(self, buf, format: str) -> None:
            buf.write(self.tag.encode())

    class FakeTokenizer:
        def apply_chat_template(self, msgs, tokenize, add_generation_prompt):
            parts = msgs[0]["content"]
            return "".join("#" if p["type"] == "image" else p["text"] for p in parts) + ">"

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [IMG_TOKEN if c == "#" else ord(c) for c in text]

    rows = [{"question": f"q{i}", "options": "['a','b']", "image_1": FakeImage(f"i{i}"), "image_2": FakeImage("j") if i % 3 == 0 else None}
            for i in range(12)] + [{"question": "no image", "image_1": None}]
    a = build_mm_prompts(rows, FakeTokenizer(), count=4, multi=1, image_fields=("image_1", "image_2"), seed=3)
    b = build_mm_prompts(rows, FakeTokenizer(), count=4, multi=1, image_fields=("image_1", "image_2"), seed=3)
    assert a == b and len(a) == 4
    assert [len(p["image_data"]) for p in a] == [1, 1, 1, 2]
    for p in a:
        assert p["input_ids"].count(IMG_TOKEN) == len(p["image_data"])
        assert all(u.startswith("data:image/png;base64,") for u in p["image_data"])


def test_vllm_token_ids_capture_compares_with_sglang_reference(tmp_path: Path) -> None:
    """Cross-engine reference: an OpenAI-backend capture with token IDs lines up with an SGLang-backend capture."""
    s_sgl, s_vllm, s_vllm_off = _start_mock_sglang(0.0), _start_mock_openai(0.0), _start_mock_openai(0.9)
    try:
        prompts = [list(range(1, 16)), list(range(30, 45))]
        kw = {"new_tokens": 5, "win": 5, "topk": 8, "decode_tf_steps": 4}
        ref_p, same_p, off_p, text_p = (tmp_path / f"{n}.json" for n in ("sgl", "vllm", "vllm_off", "vllm_text"))
        capture_run(SGLangBackend(f"http://127.0.0.1:{s_sgl.server_address[1]}"), prompts, str(ref_p), **kw)
        url = f"http://127.0.0.1:{s_vllm.server_address[1]}"
        capture_run(OpenAIBackend(url, model="m", token_ids=True), prompts, str(same_p), ref_path=str(ref_p), **kw)
        capture_run(OpenAIBackend(f"http://127.0.0.1:{s_vllm_off.server_address[1]}", model="m", token_ids=True), prompts, str(off_p), ref_path=str(ref_p), **kw)
        capture_run(OpenAIBackend(url, model="m"), prompts, str(text_p), ref_path=str(ref_p), **kw)
        ref = json.loads(ref_p.read_text())
        rep = compare_results("sgl", ref, [(n, json.loads(p.read_text())) for n, p in (("same", same_p), ("off", off_p), ("text", text_p))])
        same, off, text = (c["decode_tf"] for c in rep["candidates"])
        assert same["fwd_mean"] < 1e-9 and same["top1_diff_pct"] == 0.0  # same distribution, keys line up
        assert off["fwd_mean"] > 0.02  # a real difference still shows
        assert text["fwd_mean"] > 1.0  # without token IDs the keys never match: why the flag exists
    finally:
        for srv in (s_sgl, s_vllm, s_vllm_off):
            srv.shutdown()
