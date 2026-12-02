"""Unified CLI for llm-parity-kl."""

from __future__ import annotations

import argparse
import json

from .backends import make_backend
from .capture import capture_run
from .prompts import build_mm_prompts, build_prompts_from_texts, load_texts_from_jsonl, save_prompts
from .report import compare_results, evaluate_gate, format_report, load_result


def _cmd_prompts(args: argparse.Namespace) -> int:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit("Install prompt extras first: uv pip install 'llm-parity-kl[prompts]'") from exc

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    if args.jsonl:
        texts = load_texts_from_jsonl(args.jsonl, field=args.text_field)
    else:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise SystemExit("Install prompt extras first: uv pip install 'llm-parity-kl[prompts]'") from exc
        ds = load_dataset(args.dataset, split=args.split)
        texts = [str(row[args.text_field]) for row in ds if row.get(args.text_field)]

    prompts = build_prompts_from_texts(
        texts,
        tok,
        long_count=args.long_count,
        short_count=args.short_count,
        long_min=args.long_min,
        long_max=args.long_max,
        short_min=args.short_min,
        short_max=args.short_max,
        seed=args.seed,
    )
    if not prompts:
        raise SystemExit("No prompts matched the requested length ranges.")
    save_prompts(prompts, args.out)
    print(f"wrote {len(prompts)} prompts to {args.out}: lengths={[len(p) for p in prompts]}")
    return 0


def _cmd_prompts_mm(args: argparse.Namespace) -> int:
    try:
        from datasets import load_dataset
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit("Install prompt extras first: uv pip install 'llm-parity-kl[prompts]'") from exc

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    ds = load_dataset(args.dataset, args.config, split=args.split)
    prompts = build_mm_prompts(
        ds,
        tok,
        count=args.count,
        multi=args.multi,
        image_fields=tuple(args.image_fields.split(",")),
        text_fields=tuple(args.text_fields.split(",")),
        seed=args.seed,
    )
    if not prompts:
        raise SystemExit(f"No rows with images in {args.dataset} (image fields {args.image_fields}).")
    save_prompts(prompts, args.out)
    print(f"wrote {len(prompts)} image prompts to {args.out}: images={[len(p['image_data']) for p in prompts]}, "
          f"lengths={[len(p['input_ids']) for p in prompts]} (before image expansion)")
    return 0


def _cmd_capture(args: argparse.Namespace) -> int:
    with open(args.prompts) as f:
        prompts = json.load(f)
    backend = make_backend(args.backend, url=args.url, model=args.model, api_key=args.api_key, token_ids=args.token_ids)
    res = capture_run(
        backend=backend,
        prompts=prompts,
        out_path=args.out,
        ref_path=args.ref,
        new_tokens=args.new_tokens,
        win=args.win,
        topk=args.topk,
        decode_tf_steps=args.decode_tf_steps,
    )
    print(
        f"done in {res['t']:.1f}s: {len(prompts)} prompts, {res['new']} new, "
        f"{res['decode_tf_steps']} decode-TF, topk={res['topk']}, phases={res['phases']} -> {args.out}"
    )
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    ref = load_result(args.ref, kl_dir=args.kl_dir)
    cands = [(tag, load_result(tag, kl_dir=args.kl_dir)) for tag in args.candidates]
    rep = compare_results(args.ref, ref, cands, long_threshold=args.long_threshold)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(format_report(rep))
    return 0


def _cmd_gate(args: argparse.Namespace) -> int:
    ref = load_result(args.ref, kl_dir=args.kl_dir)
    cands = [(args.noise_repeat, load_result(args.noise_repeat, kl_dir=args.kl_dir))] + [
        (tag, load_result(tag, kl_dir=args.kl_dir)) for tag in args.candidates
    ]
    rep = compare_results(args.ref, ref, cands, long_threshold=args.long_threshold)
    passed, failures = evaluate_gate(
        rep,
        max_ratio=args.max_ratio,
        abs_floor_kl=args.abs_floor_kl,
        abs_floor_jsd=args.abs_floor_jsd,
        max_top1_excess_pct=args.max_top1_excess_pct,
        require_decode_tf=args.require_decode_tf,
    )
    if args.json:
        print(json.dumps({"passed": passed, "failures": failures, "report": rep}, indent=2))
    else:
        print(format_report(rep))
        print("\n=== GATE VERDICT ===")
        if passed:
            print("PASS: all candidates are within the calibrated noise floor.")
        else:
            print("FAIL:")
            for msg in failures:
                print(f"  - {msg}")
    return 0 if passed else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="llm-parity-kl",
        description="Decode-mode teacher-forced KL divergence parity harness for LLM inference engines.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("prompts", help="Build a reproducible short+long token-ID prompt set")
    sp.add_argument("--model", required=True, help="HF tokenizer ID or local path")
    sp.add_argument("--out", required=True, help="Output prompts.json path")
    sp.add_argument("--jsonl", default=None, help="Local JSONL file (otherwise loads --dataset from HF)")
    sp.add_argument("--dataset", default="THUDM/LongBench-v2", help="HF dataset name")
    sp.add_argument("--split", default="train")
    sp.add_argument("--text-field", default="context")
    sp.add_argument("--long-count", type=int, default=8)
    sp.add_argument("--short-count", type=int, default=8)
    sp.add_argument("--long-min", type=int, default=12_000)
    sp.add_argument("--long-max", type=int, default=32_000)
    sp.add_argument("--short-min", type=int, default=1_500)
    sp.add_argument("--short-max", type=int, default=4_500)
    sp.add_argument("--seed", type=int, default=35)
    sp.add_argument("--trust-remote-code", action="store_true")
    sp.set_defaults(func=_cmd_prompts)

    si = sub.add_parser("prompts-mm", help="Build a reproducible image prompt set (SGLang backend only)")
    si.add_argument("--model", required=True, help="HF tokenizer ID or local path (its chat template renders the images)")
    si.add_argument("--out", required=True, help="Output prompts.json path")
    si.add_argument("--dataset", default="MMMU/MMMU_Pro")
    si.add_argument("--config", default="standard (10 options)")
    si.add_argument("--split", default="test")
    si.add_argument("--image-fields", default="image_1,image_2,image_3,image_4,image_5,image_6,image_7")
    si.add_argument("--text-fields", default="question,options")
    si.add_argument("--count", type=int, default=8)
    si.add_argument("--multi", type=int, default=2, help="How many of --count have 2+ images")
    si.add_argument("--seed", type=int, default=35)
    si.add_argument("--trust-remote-code", action="store_true")
    si.set_defaults(func=_cmd_prompts_mm)

    sc = sub.add_parser("capture", help="Capture prefill + decode teacher-forced logprobs from a server")
    sc.add_argument("--url", required=True, help="Base server URL (e.g. http://127.0.0.1:30000)")
    sc.add_argument("--prompts", required=True,
                    help='Path to prompts.json: token-ID lists, or {"input_ids", "image_data"} entries from prompts-mm')
    sc.add_argument("--out", required=True, help="Output result.json path")
    sc.add_argument("--ref", default=None, help="Reference result.json (enables Phase C + Phase D on ref tokens)")
    sc.add_argument("--backend", choices=("sglang", "openai"), default="sglang")
    sc.add_argument("--model", default=None, help="Model name (required for --backend openai)")
    sc.add_argument("--api-key", default=None, help="Optional Bearer API key for --backend openai")
    sc.add_argument(
        "--token-ids",
        action="store_true",
        help="--backend openai on vLLM: key top-K by token ID (return_tokens_as_token_ids) so the result compares "
        "with SGLang-backend captures",
    )
    sc.add_argument("--new-tokens", type=int, default=256)
    sc.add_argument("--win", type=int, default=512)
    sc.add_argument("--topk", type=int, default=50)
    sc.add_argument("--decode-tf-steps", type=int, default=64)
    sc.set_defaults(func=_cmd_capture)

    sm = sub.add_parser("compare", help="Compare one or more candidate runs against a reference run")
    sm.add_argument("ref", help="Reference result.json path or tag under --kl-dir")
    sm.add_argument("candidates", nargs="*", help="Candidate result.json paths or tags")
    sm.add_argument("--kl-dir", default="kl")
    sm.add_argument("--long-threshold", type=int, default=10_000)
    sm.add_argument("--json", action="store_true")
    sm.set_defaults(func=_cmd_compare)

    sg = sub.add_parser("gate", help="Pass/fail gate candidates against ref + noise-floor repeat")
    sg.add_argument("ref", help="Reference result.json path or tag")
    sg.add_argument("noise_repeat", help="Relaunched identical reference result.json (noise floor)")
    sg.add_argument("candidates", nargs="+", help="Candidate result.json paths or tags to gate")
    sg.add_argument("--kl-dir", default="kl")
    sg.add_argument("--long-threshold", type=int, default=10_000)
    sg.add_argument("--max-ratio", type=float, default=1.35)
    sg.add_argument("--abs-floor-kl", type=float, default=0.005)
    sg.add_argument("--abs-floor-jsd", type=float, default=0.002)
    sg.add_argument("--max-top1-excess-pct", type=float, default=1.5)
    sg.add_argument("--require-decode-tf", action="store_true")
    sg.add_argument("--json", action="store_true")
    sg.set_defaults(func=_cmd_gate)

    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
