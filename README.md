# llm-parity-kl

Decode-mode teacher-forced KL divergence parity harness and Agent Skill for verifying LLM inference engines (SGLang, vLLM, TensorRT-LLM, llama.cpp) across kernels, PR stacks, and quantization flags.

## Why this exists

- **Free greedy generation diverges on ties:** A `1e-4` BF16 rounding difference flips one token at step 12, making the rest of the sequence incomparable.
- **Single-pass prefill teacher forcing misses decode bugs:** Modern inference engines run completely different kernels and KV-cache paths for prefill vs. decode. A lossy decode kernel (such as FP8 attention `P·V`) can look flat on prefill median KL while degrading decode.
- **Clipped medians hide tail spikes:** A RoPE, KV-cache, or special-token bug barely moves median KL unless you track unclipped `mean`, `p99`, `max`, `JSD`, `short vs. long`, and `early vs. late` position drift.

`llm-parity-kl` captures both single-pass prefill and **step-by-step decode-mode teacher forcing** (via prefix caching, verifying `cached_tokens` on every step), then computes **Forward KL**, **Reverse KL**, and **JSD** in FP64 over the **union of top-K distributions plus a lumped `(1 - sum P)` tail bucket**.

## Install

```bash
# Run directly with uvx
uvx --from git+https://github.com/vincentzed/llm-parity-kl llm-parity-kl --help

# Or install as a CLI tool
uv tool install git+https://github.com/vincentzed/llm-parity-kl

# Optional: include HF datasets/transformers for building prompt sets
uv pip install "llm-parity-kl[prompts] @ git+https://github.com/vincentzed/llm-parity-kl"
```

## Agent Skill

Install the included skill (`skills/llm-parity-kl/SKILL.md`) for Claude Code, Codex CLI, or Antigravity:

```bash
npx skills add vincentzed/llm-parity-kl
```

Or symlink `skills/llm-parity-kl` directly into `~/.claude/skills/`, `~/.codex/skills/`, or `~/.agents/skills/`.

## Quickstart

1. **Build a fixed short + long prompt set (once):**

```bash
llm-parity-kl prompts \
  --model <hf-model-or-path> \
  --dataset THUDM/LongBench-v2 --text-field context \
  --long-count 8 --short-count 8 \
  --trust-remote-code \
  --out kl/prompts.json
```

   For a vision model, also build an image prompt set and gate it as its own run (SGLang backend):

```bash
llm-parity-kl prompts-mm --model <hf-model-or-path> --trust-remote-code --out kl/prompts-mm.json
```

   Entries are `{"input_ids", "image_data"}`: one image placeholder per image from the model's chat template; the server
   expands them. Prefill windows cover only output positions for image prompts; Phase D is the main signal.

2. **Capture the baseline and a relaunched baseline repeat (noise floor):**

```bash
# Baseline (SGLang native backend; use `--backend openai --model <name>` for vLLM/TRT-LLM/llama.cpp)
llm-parity-kl capture --url http://127.0.0.1:30000 --prompts kl/prompts.json --out kl/main/result.json

# Relaunch the exact same baseline server to measure intrinsic run-to-run noise
llm-parity-kl capture --url http://127.0.0.1:30000 --prompts kl/prompts.json \
  --ref kl/main/result.json --out kl/main_r2/result.json
```

3. **Capture your candidate against `--ref` (forces identical Phase D decode tokens):**

```bash
llm-parity-kl capture --url http://127.0.0.1:30000 --prompts kl/prompts.json \
  --ref kl/main/result.json --out kl/cand/result.json
```

4. **Compare or gate:**

```bash
llm-parity-kl compare kl/main/result.json kl/main_r2/result.json kl/cand/result.json

# Automated CI/agent gate (exit 0 = PASS, exit 1 = FAIL; add --json for structured output)
llm-parity-kl gate --require-decode-tf \
  kl/main/result.json kl/main_r2/result.json kl/cand/result.json
```

## What each capture phase runs

- **Phase A (greedy decode):** Flush cache, generate `new_tokens` (default `256`) greedily one prompt at a time. Used as the golden reference trajectory when `--ref` is omitted.
- **Phase B & B2 (prefill + repeatability):** Flush cache, single-pass prefill of `prompt + own_output`, recording top-K logprobs over the last `win` (`512`) prompt tokens + `new_tokens` output tokens; `B2` repeats `B` on the same server to measure same-server repeatability.
- **Phase C (ref prefill, when `--ref` is passed):** Flush cache, single-pass prefill of `prompt + ref_output`.
- **Phase D (decode-mode teacher forcing):** Flush once per prompt, prefill `prompt`, then send `prompt + y[:t]` (`max_new_tokens=1`, no cache flush) for `t = 0..decode_tf_steps-1` (default `64`) over the reference trajectory `y`, recording top-K (`50`) distributions and `cached_tokens` at every step.

## Metrics reported

- **Divergences (union top-K + lumped tail bucket in FP64):** Forward KL `D_KL(P_ref || Q_cand)` (`median`, unclipped `mean`, `p99`, `max`), Reverse KL `D_KL(Q_cand || P_ref)` (`mean`), Jensen-Shannon Divergence `JSD` (`mean`), and `top-1 differs %`.
- **Self-consistency (`selfkit`):** Decode vs. prefill logprob divergence on each server's own generated tokens.
- **Diagnostics:** Short (`<10k`) vs. long (`>=10k`) context split, 1st-half vs. 2nd-half positional drift, and Phase D prefix-cache hit rate + median uncached tokens per step.

## Development

```bash
uv run --extra dev pytest
uv run --extra dev ruff check src tests
```
