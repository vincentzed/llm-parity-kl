---
name: llm-parity-kl
description: Run decode-mode teacher-forced KL divergence accuracy parity checks across LLM inference engines, kernels, or quantization flags (SGLang, vLLM, TensorRT-LLM, llama.cpp). Use when verifying numerical parity, gating kernel/PR changes for lossless accuracy, or diagnosing prefill/decode/KV-cache regressions.
---

# LLM Accuracy Parity Check (`llm-parity-kl`)

Use this skill whenever you need to verify that an inference engine change (new CUDA kernel, PR stack, quantization switch, KV-cache change, or engine port) preserves output probability distributions relative to a golden baseline.

## Core Rules (Read First)

1. **Always measure a noise floor first.** Relaunch the exact reference server twice (`ref` and `ref_r2`). MoE, NVFP4, sparse-attention, and FP8-KV models have nonzero run-to-run KL even against themselves. Judge every candidate against `ref_r2`, not against `0`.
2. **Never trust single-pass prefill KL alone.** Prefill and decode use different kernels and KV-cache paths. A decode-only bug or lossy decode flag (e.g. FP8 attention P·V) can look flat on prefill median KL while breaking decode. Always capture **Phase D (decode-mode teacher forcing)** by passing `--ref <ref/result.json>`.
3. **Never rely only on median or clipped mean.** Check **unclipped mean**, **p99**, **max**, **JSD**, **top-1 flip %**, **short vs. long context**, and **early vs. late position drift**.
4. **Match chunking and run batch_size=1 for clean ablation.** Different chunked-prefill sizes or dynamic batch boundaries shift BF16-in-chunk vs. FP8-KV-pool transitions and add noise larger than individual kernel changes. Run with identical `--chunked-prefill-size` on reference and candidate.
5. **Disable simulated speculative acceptance** (e.g. unset `SGLANG_SIMULATE_ACC_*`) so real draft/verify runs during capture.

## Install / Run

No permanent install required if `uv` is available:

```bash
uvx --from git+https://github.com/vincentzed/llm-parity-kl llm-parity-kl --help
```

Or install locally once:

```bash
uv tool install git+https://github.com/vincentzed/llm-parity-kl
```

## 4-Step Workflow

### Step 1: Build or reuse a fixed prompt set (`prompts.json`)

Create a balanced mix of **long** (12k–32k tokens, triggers sparse attention / long-range KV & RoPE) and **short** (1.5k–4.5k tokens) prompts once and reuse the exact same file across all runs:

```bash
llm-parity-kl prompts \
  --model <hf-model-or-local-path> \
  --dataset THUDM/LongBench-v2 --text-field context \
  --long-count 8 --short-count 8 \
  --trust-remote-code \
  --out kl/prompts.json
```

If you already have a local JSONL of prompts (`{"text": "..."}`):

```bash
llm-parity-kl prompts --model <hf-model> --jsonl prompts.jsonl --text-field text --out kl/prompts.json
```

For a vision model, also build an **image prompt set** and capture/gate it separately (text KL never runs the vision encoder):

```bash
llm-parity-kl prompts-mm --model <hf-model> --trust-remote-code --out kl/prompts-mm.json  # 8 MMMU-Pro rows, 2 with 2+ images
```

Each entry is `{"input_ids", "image_data"}`: the model's chat template renders one image placeholder per image, and every
request sends the same images, so the server expands them identically in both engines. SGLang backend only. Prefill
windows cover only the output positions of an image prompt; decode-mode teacher forcing (Phase D) is the main signal.

### Step 2: Capture the reference baseline + its noise-floor repeat

Start the baseline server (default upstream SGLang / vLLM / HF-backed reference) and capture `ref`:

```bash
# SGLang native backend (preferred when testing SGLang — gives exact token IDs + cache stats)
llm-parity-kl capture \
  --backend sglang \
  --url http://127.0.0.1:30000 \
  --prompts kl/prompts.json \
  --out kl/main/result.json

# OpenAI-compatible backend (vLLM, TensorRT-LLM, llama.cpp, SGLang OAI)
llm-parity-kl capture \
  --backend openai --model <served-model-name> \
  --url http://127.0.0.1:8000 \
  --prompts kl/prompts.json \
  --out kl/main/result.json
```

Restart the **exact same baseline server** and capture the noise-floor repeat with `--ref`:

```bash
llm-parity-kl capture \
  --backend sglang \
  --url http://127.0.0.1:30000 \
  --prompts kl/prompts.json \
  --ref kl/main/result.json \
  --out kl/main_r2/result.json
```

### Step 3: Capture each candidate against `--ref`

Start your candidate server (with the exact same `--chunked-prefill-size` as the baseline) and pass `--ref kl/main/result.json` so Phase D teacher-forces step-by-step over the exact same reference tokens:

```bash
llm-parity-kl capture \
  --backend sglang \
  --url http://127.0.0.1:30000 \
  --prompts kl/prompts.json \
  --ref kl/main/result.json \
  --out kl/cand/result.json
```

Key flags:
- `--topk 50` (default `50`; increase to `100` if server supports it for tighter tail bounds)
- `--decode-tf-steps 64` (default `64` forced decode steps/prompt = `1,024` steps on 16 prompts)
- `--win 512` (prefill evaluation window on the last 512 prompt tokens)

**Cross-engine reference (e.g. vLLM vs SGLang):** capture vLLM with `--backend openai --model <name> --token-ids`
(start vLLM with `--max-logprobs 50`). Token IDs make its top-K line up with SGLang-backend captures; without the flag the
keys are token text and never match. Cross-engine KL sits above either engine's own noise, so read it with `compare`
against the other engine's distance, not with `gate`.

### Step 4: Compare and gate

Print the full 3-section report (Prefill TF, Short/Long & Early/Late breakdown, Decode-Mode TF + prefix-cache verification):

```bash
llm-parity-kl compare kl/main/result.json kl/main_r2/result.json kl/cand/result.json
```

Run an automated pass/fail gate (exit code `0` = PASS, `1` = FAIL; add `--json` for machine-readable output):

```bash
llm-parity-kl gate --require-decode-tf \
  kl/main/result.json kl/main_r2/result.json kl/cand/result.json
```

## How to Interpret Results

1. **Check `cache_hit` and `med_unc` in Section 3 first.**
   - `cache_hit` should be near `100%`. If it is `0%`, prefix caching is off and Phase D is re-prefilling instead of testing decode.
   - `med_unc` is `1.0` for standard KV-cache models. On hybrid Mamba/GDN models with page-aligned state checkpoints, `med_unc` equals half the page/block size (e.g. `32.0` for 64-token pages) while still reusing the full multi-10k prefix.
2. **Compare `cand` directly against `main_r2` (noise floor), not `0`.**
   - **Pass (lossless):** Decode-TF `fwd_mean`, `fwd_p99`, `jsd_mean`, and `top1_diff_pct` sit inside the `main_r2` noise band; `late` does not trend sharply above `early`; `long` does not spike vs `short`.
   - **Fail / lossy:** Noticeable rise in `fwd_median` (e.g. MXFP8 LM head), `fwd_mean` / `p99` / `selfkit` (e.g. FP8 attention P·V), or `jsd_mean` / `top1_diff_pct` above the noise floor.
3. **Rule-of-thumb absolute bands (dense models; MoE is naturally 2–5x higher):**
   - Same precision, new engine/kernel: mean KL `1e-5` to `1e-3` (red flag `> 5e-3` above noise floor)
   - FP8 weights or FP8 KV cache: mean KL `1e-3` to `1e-2` (red flag `> 3e-2`)
   - INT4 / W4A16 quantization: mean KL `1e-2` to `5e-2` (red flag `> 0.1`)
4. **Known blind spots not covered by batch=1 teacher forcing:**
   - **Concurrency / batching bugs:** Re-test under concurrent mixed-length load.
   - **Sampler bugs (`top_p`, `min_p`, grammar):** Unit-test post-logit samplers on synthetic logit tensors.
   - **Non-greedy speculative rejection sampling:** Run a two-sample chi-squared test with spec-dec ON vs OFF.
