"""Grounded generation behind a small backend adapter.

Backends (LLM_BACKEND):
  * local     - Flan-T5 via transformers (default, CPU, no key). Cost = 0.
  * anthropic - Claude via the `anthropic` SDK (needs ANTHROPIC_API_KEY).
  * openai    - OpenAI chat completions via the `openai` SDK (needs OPENAI_API_KEY).

Every backend returns text plus token usage, so cost and latency are tracked the
same way regardless of where the model runs. The prompt is identical across
backends: answer ONLY from the numbered passages, cite them as [n], and reply
exactly INSUFFICIENT_CONTEXT if they don't contain the answer.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from .config import settings
from .schemas import ScoredChunk, Usage

INSUFFICIENT = "INSUFFICIENT_CONTEXT"

PROMPT = """You are a compliance assistant. Answer the QUESTION using ONLY the \
numbered CONTEXT passages below. Every sentence must end with the [number] of the \
passage that supports it. Do not use outside knowledge. If the passages do not \
contain the answer, reply with exactly: {sentinel}

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""

DEFAULT_MODELS = {
    "local": "google/flan-t5-base",
    "anthropic": "claude-haiku-5-5",
    "openai": "gpt-4o-mini",
}


@dataclass
class GenerationResult:
    text: str
    usage: Usage


class Generator(Protocol):
    model: str

    def generate(self, prompt: str) -> GenerationResult: ...


def build_context(scored: list[ScoredChunk]) -> str:
    return "\n\n".join(
        f"[{i}] ({sc.chunk.citation()}) {sc.chunk.text}" for i, sc in enumerate(scored, start=1)
    )


def build_prompt(question: str, scored: list[ScoredChunk]) -> str:
    return PROMPT.format(sentinel=INSUFFICIENT, context=build_context(scored), question=question)


# ---- pricing ---------------------------------------------------------------
@lru_cache(maxsize=1)
def _pricing(path: str) -> dict:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")).get("models", {}) if p.exists() else {}


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """USD cost from config/pricing.json (per 1M tokens). None when price unknown."""
    price = _pricing(str(settings.pricing_file)).get(model)
    if not price or price.get("input") is None or price.get("output") is None:
        return None
    return round((input_tokens * price["input"] + output_tokens * price["output"]) / 1_000_000, 8)


# ---- backends --------------------------------------------------------------
class LocalFlanT5:
    def __init__(self, model: str) -> None:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.model = model
        self._tok = AutoTokenizer.from_pretrained(model)
        self._gen = AutoModelForSeq2SeqLM.from_pretrained(model)

    def generate(self, prompt: str) -> GenerationResult:
        inputs = self._tok(prompt, return_tensors="pt", truncation=True, max_length=1024)
        out = self._gen.generate(**inputs, max_new_tokens=settings.max_new_tokens, num_beams=4)
        text = self._tok.decode(out[0], skip_special_tokens=True).strip()
        n_in, n_out = int(inputs["input_ids"].shape[1]), int(out.shape[1])
        return GenerationResult(text, Usage(self.model, n_in, n_out, estimate_cost(self.model, n_in, n_out)))


class AnthropicGenerator:
    def __init__(self, model: str) -> None:
        import anthropic

        self.model = model
        self._client = anthropic.Anthropic()

    def generate(self, prompt: str) -> GenerationResult:
        msg = self._client.messages.create(
            model=self.model,
            max_tokens=settings.max_new_tokens,
            temperature=0,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()
        n_in, n_out = msg.usage.input_tokens, msg.usage.output_tokens
        return GenerationResult(text, Usage(self.model, n_in, n_out, estimate_cost(self.model, n_in, n_out)))


class OpenAIGenerator:
    def __init__(self, model: str) -> None:
        from openai import OpenAI

        self.model = model
        self._client = OpenAI()

    def generate(self, prompt: str) -> GenerationResult:
        resp = self._client.chat.completions.create(
            model=self.model,
            max_tokens=settings.max_new_tokens,
            temperature=0,
            messages=[{"role": "user", "content": prompt}],
        )
        text = (resp.choices[0].message.content or "").strip()
        n_in, n_out = resp.usage.prompt_tokens, resp.usage.completion_tokens
        return GenerationResult(text, Usage(self.model, n_in, n_out, estimate_cost(self.model, n_in, n_out)))


_BACKENDS = {"local": LocalFlanT5, "anthropic": AnthropicGenerator, "openai": OpenAIGenerator}
_instance: Generator | None = None


def get_generator() -> Generator:
    global _instance
    if _instance is None:
        backend = settings.llm_backend.lower()
        if backend not in _BACKENDS:
            raise ValueError(f"Unknown LLM_BACKEND={backend!r}; choose one of {list(_BACKENDS)}")
        _instance = _BACKENDS[backend](settings.llm_model or DEFAULT_MODELS[backend])
    return _instance


def generate(question: str, scored: list[ScoredChunk]) -> GenerationResult:
    return get_generator().generate(build_prompt(question, scored))
