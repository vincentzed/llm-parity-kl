"""Inference server backends for logprob capture (SGLang native and OpenAI-compatible)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import requests


@dataclass
class GenerateResult:
    """Normalized response for one generation or prefill request."""

    output_ids: list[int]
    output_lp: list[float | None]
    output_top: list[list[list[float | int]]]  # [[token_id, logprob], ...] per output position
    input_ids: list[int]
    input_lp: list[float | None]
    input_top: list[list[list[float | int]]]  # [[token_id, logprob], ...] per input position
    prompt_tokens: int
    cached_tokens: int


class Backend(Protocol):
    name: str

    def flush_cache(self) -> None: ...

    def generate(
        self,
        input_ids: list[int],
        max_new_tokens: int,
        logprob_start_len: int,
        topk: int,
        image_data: list[str] | None = None,
    ) -> GenerateResult: ...


def _pack_sglang_top(raw_top: list[Any] | None) -> list[list[list[float | int]]]:
    if not raw_top:
        return []
    return [[[int(t[1]), float(t[0])] for t in row] if row else [] for row in raw_top]


class SGLangBackend:
    """Native SGLang /generate + /flush_cache backend (exact token IDs + prefix-cache telemetry)."""

    name = "sglang"

    def __init__(self, url: str, timeout: float = 3600.0) -> None:
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def flush_cache(self) -> None:
        r = self.session.post(f"{self.url}/flush_cache", params={"timeout": 60}, timeout=120)
        r.raise_for_status()

    def generate(
        self,
        input_ids: list[int],
        max_new_tokens: int,
        logprob_start_len: int,
        topk: int,
        image_data: list[str] | None = None,
    ) -> GenerateResult:
        body: dict[str, Any] = {
            "input_ids": input_ids,
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": max_new_tokens,
                "ignore_eos": True,
            },
            "return_logprob": True,
            "return_text_in_logprobs": False,
            "logprob_start_len": logprob_start_len,
            "top_logprobs_num": topk,
        }
        if image_data:
            # input_ids carry one image placeholder per image; the server's processor expands them
            body["image_data"] = image_data
        r = self.session.post(f"{self.url}/generate", json=body, timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        meta = data["meta_info"]

        in_tok = meta.get("input_token_logprobs") or []
        out_tok = meta.get("output_token_logprobs") or []
        return GenerateResult(
            output_ids=[int(x) for x in (data.get("output_ids") or [])],
            output_lp=[None if x[0] is None else float(x[0]) for x in out_tok],
            output_top=_pack_sglang_top(meta.get("output_top_logprobs")),
            input_ids=[int(x[1]) for x in in_tok],
            input_lp=[None if x[0] is None else float(x[0]) for x in in_tok],
            input_top=_pack_sglang_top(meta.get("input_top_logprobs")),
            prompt_tokens=int(meta.get("prompt_tokens") or len(input_ids)),
            cached_tokens=int(meta.get("cached_tokens") or 0),
        )


class OpenAIBackend:
    """OpenAI-compatible /v1/completions backend (vLLM, TRT-LLM, llama.cpp, SGLang OAI).

    Uses token-ID prompts (`prompt: list[int]`) when supported by vLLM/SGLang/TRT-LLM,
    and keys top-K entries by stable token string or integer ID. With token_ids=True (vLLM's
    `return_tokens_as_token_ids`), entries come back as "token_id:<n>" and are keyed by the integer, so the
    result compares directly with an SGLang-backend capture (cross-engine reference).
    """

    name = "openai"

    def __init__(
        self, url: str, model: str, api_key: str | None = None, timeout: float = 3600.0, token_ids: bool = False
    ) -> None:
        self.url = url.rstrip("/")
        self.model = model
        self.token_ids = token_ids
        self.timeout = timeout
        self.session = requests.Session()
        if api_key:
            self.session.headers["Authorization"] = f"Bearer {api_key}"

    def flush_cache(self) -> None:
        # Best-effort cache flush if the server exposes SGLang/vLLM flush endpoints; no-op otherwise.
        for path in ("/flush_cache", "/reset_prefix_cache"):
            try:
                r = self.session.post(f"{self.url}{path}", timeout=10)
                if r.ok:
                    return
            except requests.RequestException:
                pass

    @staticmethod
    def _key(tok: Any) -> Any:
        """"token_id:123" (vLLM return_tokens_as_token_ids) -> 123; anything else unchanged."""
        if isinstance(tok, str) and tok.startswith("token_id:"):
            return int(tok[9:])
        return tok

    @classmethod
    def _pack_oai_top(cls, raw_top: list[dict[str, float] | None] | None) -> list[list[list[Any]]]:
        if not raw_top:
            return []
        return [[[cls._key(k), float(v)] for k, v in row.items()] if row else [] for row in raw_top]

    def generate(
        self,
        input_ids: list[int],
        max_new_tokens: int,
        logprob_start_len: int,
        topk: int,
        image_data: list[str] | None = None,
    ) -> GenerateResult:
        if image_data:
            raise ValueError("image prompts need --backend sglang (/v1/completions takes no images)")
        echo = max_new_tokens == 0
        body: dict[str, Any] = {
            "model": self.model,
            "prompt": input_ids,
            "max_tokens": max_new_tokens,
            "temperature": 0.0,
            "logprobs": topk,
            "echo": echo,
            "ignore_eos": True,
        }
        if self.token_ids:
            body["return_tokens_as_token_ids"] = True
        endpoint = f"{self.url}/v1/completions" if not self.url.endswith("/v1") else f"{self.url}/completions"
        r = self.session.post(endpoint, json=body, timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        choice = data["choices"][0]
        lp_obj = choice.get("logprobs") or {}
        toks = lp_obj.get("tokens") or []
        tok_lps = lp_obj.get("token_logprobs") or []
        top_lps = lp_obj.get("top_logprobs") or []
        usage = data.get("usage") or {}
        pt_details = usage.get("prompt_tokens_details") or {}
        cached = int(pt_details.get("cached_tokens") or usage.get("cached_tokens") or 0)
        prompt_tokens = int(usage.get("prompt_tokens") or len(input_ids))

        if echo:
            start = max(0, logprob_start_len)
            return GenerateResult(
                output_ids=[],
                output_lp=[],
                output_top=[],
                input_ids=list(input_ids[start:]),
                input_lp=[None if v is None else float(v) for v in tok_lps[start:]],
                input_top=self._pack_oai_top(top_lps[start:]),
                prompt_tokens=prompt_tokens,
                cached_tokens=cached,
            )

        out_ids = [int(x) for x in (choice.get("token_ids") or [])]
        if not out_ids:
            # Fall back to token strings if server omits integer token_ids
            out_ids = [self._key(t) for t in toks]
        return GenerateResult(
            output_ids=out_ids,
            output_lp=[None if v is None else float(v) for v in tok_lps],
            output_top=self._pack_oai_top(top_lps),
            input_ids=[],
            input_lp=[],
            input_top=[],
            prompt_tokens=prompt_tokens,
            cached_tokens=cached,
        )


def make_backend(
    name: str, url: str, model: str | None = None, api_key: str | None = None, token_ids: bool = False
) -> Backend:
    if name == "sglang":
        return SGLangBackend(url)
    if name == "openai":
        if not model:
            raise ValueError("--model is required when --backend openai is used")
        return OpenAIBackend(url, model=model, api_key=api_key, token_ids=token_ids)
    raise ValueError(f"Unsupported backend: {name!r} (expected 'sglang' or 'openai')")
