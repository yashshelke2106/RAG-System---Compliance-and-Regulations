"""End-to-end RAG orchestration with a three-gate refusal policy.

Gate 1 (retrieval): best cross-encoder score < REFUSAL_THRESHOLD -> refuse
        without calling the generator (saves cost and latency).
Gate 2 (generation): the model emits INSUFFICIENT_CONTEXT, or only says what the
        passages leave out -> refuse.
Gate 3 (citations, optional): STRICT_CITATIONS=true and the answer has no valid
        [n] citation -> refuse rather than return an unverifiable claim.

Access control happens in retrieval, so a user who can't see the relevant
document hits Gate 1 and gets the same refusal as an out-of-corpus question.

Guardrails (guardrails.py) run before retrieval (prompt injection -> block,
PII -> redact) and after generation (figures not in the cited passages ->
block, reversed duties -> block, prompt leakage -> block, PII -> redact).

Answers are cached per (question, roles, index version, model, answer config). Every call,
cached or not, is timed, exported to Prometheus and written to the audit log.
"""
from __future__ import annotations

import hashlib
import json
import os
import time

from . import __version__
from .access import SYSTEM, Principal
from .cache import AnswerCache, cache_key
from .citations import (
    build_citations,
    filter_to_used,
    outline,
    passage_citations,
    split_sentences,
    strip_invalid_markers,
    verify_citations,
)
from .config import settings
from .guardrails import check_input, check_output, is_non_answer, redact_pii
from .hybrid_retriever import HybridRetriever
from .llm import INSUFFICIENT, PROMPT, GenerationError, generate, model_name
from .observability import Tracer, build_record, get_logger
from .schemas import Answer, CitationReport, Usage
from .telemetry import record_answer
from .wording import glossary_version

MODES = ("answer", "passages")
PASSAGES_SHOWN = 5

REFUSAL_MESSAGE = (
    "I can't answer that from the provided corpus. No document section in the "
    "knowledge base sufficiently addresses this question, so I won't guess. "
    "Please add a relevant source or rephrase the question."
)
BLOCKED_MESSAGE = (
    "I can only answer questions about the compliance documents in the knowledge base, "
    "and this request can't be processed. Please rephrase it as a question about policy content."
)


def prompt_version() -> str:
    return hashlib.sha256(PROMPT.encode()).hexdigest()[:12]


def answer_config() -> str:
    """Fingerprint of everything besides the question, index and model that can change
    an answer or whether it is released. Part of the cache key and the audit record."""
    s = settings
    env = {k: os.environ.get(k, "") for k in (
        "GUARD_INJECTION_ACTION", "GUARD_PII_ACTION", "GUARD_NUMERIC_ACTION", "GUARD_DUTY_ACTION",
        "OPENAI_REASONING_EFFORT", "OPENAI_REASONING_MAX_TOKENS")}
    raw = json.dumps([__version__, prompt_version(), s.refusal_threshold, s.strict_citations,
                      s.citation_support_threshold, s.reranker_model, s.dense_top_k, s.bm25_top_k, s.fusion_top_k,
                      s.rerank_top_k, s.read_next_k, glossary_version(),
                      s.rrf_k, s.max_new_tokens, env], sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:12]


class RAGPipeline:
    def __init__(self, retriever: HybridRetriever | None = None, logger=None,
                 cache: AnswerCache | None = None) -> None:
        self.retriever = retriever or HybridRetriever()
        self.logger = logger or get_logger()
        self.cache = cache
        self._version: tuple[float, str] = (0.0, "")

    def index_version(self) -> str:
        """Memoised for 10s: cheap enough per request, fresh enough after an ingest."""
        ts, v = self._version
        if time.time() - ts > 10:
            index = getattr(self.retriever, "index", None)
            v = index.version() if index is not None else "static"
            self._version = (time.time(), v)
        return v

    def answer(self, question: str, top_k: int | None = None,
               principal: Principal | None = SYSTEM, mode: str = "answer") -> Answer:
        """Mode "passages" stops after the search: no language model, no key, no cost. It has
        the same input checks, access control, first refusal gate and audit record."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        tracer = Tracer()
        with tracer.stage("input_guard"):
            g_in = check_input(question)
        question = g_in.text            # PII-redacted from here on: retrieval, LLM, cache, logs
        if g_in.blocked:
            ans = Answer(question=question, answer=BLOCKED_MESSAGE, refused=True, mode=mode,
                         refusal_reason=f"blocked_{g_in.reason}", request_id=tracer.request_id,
                         guardrails=g_in.triggered)
            ans.latency_ms = tracer.finish()
            self._emit(ans, principal, [], cache_hit=False)
            return ans
        key = None
        if self.cache is not None and principal is not None:
            key = cache_key(question, principal.roles, self.index_version(),
                            model_name() if mode == "answer" else "", top_k, f"{mode} {answer_config()}")
            hit = self.cache.get(key)
            if hit is not None:
                ans = Answer.from_dict(hit)
                ans.question, ans.request_id, ans.usage = question, tracer.request_id, Usage(ans.usage.model)
                ans.latency_ms = tracer.finish()
                self._emit(ans, principal, [], cache_hit=True)
                return ans

        with tracer.stage("wording"):
            terms = self.retriever.terms(question, principal)
        scored = self.retriever.retrieve(question, top_k=top_k, principal=principal, tracer=tracer, terms=terms)
        top_score = scored[0].score if scored else 0.0
        ans = Answer(question=question, answer="", refused=False, mode=mode, top_score=top_score,
                     request_id=tracer.request_id, guardrails=list(g_in.triggered), searched_also=terms)

        if not scored or top_score < settings.refusal_threshold:
            self._refuse(ans, "low_retrieval_score")                       # Gate 1
        elif mode == "passages":
            close = [s for s in scored if s.score >= settings.refusal_threshold]
            with tracer.stage("highlight"):
                ans.citations = passage_citations(question, close[:PASSAGES_SHOWN], self.retriever.relevance)
        else:
            scored = self.retriever.read_on(scored, principal)
            try:
                with tracer.stage("generate"):
                    gen = generate(question, scored)
            except GenerationError as e:
                ans.refusal_reason, ans.latency_ms = "generation_error", tracer.finish()
                self.logger.log(self._record(ans, principal, [s.chunk.chunk_id for s in scored]) | {"error": e.reason})
                raise
            ans.usage = gen.usage
            raw = gen.text
            if INSUFFICIENT in raw or not raw.strip():
                self._refuse(ans, "model_insufficient")                    # Gate 2
            else:
                with tracer.stage("citation_check"):
                    report = verify_citations(raw, scored)
                    clean = strip_invalid_markers(raw, len(scored))
                ans.citation_report = report
                cited = [scored[m - 1] for m in report.valid_markers] or scored
                with tracer.stage("output_guard"):
                    g_out = check_output(clean, cited)
                ans.guardrails += g_out.triggered
                if report.contradicted:
                    ans.guardrails.append("duty_reversed")
                block_duty = os.environ.get("GUARD_DUTY_ACTION", "block").lower() == "block"
                if is_non_answer(split_sentences(clean)):
                    self._refuse(ans, "model_hedged")                       # Gate 2, in the model's own words
                elif settings.strict_citations and report.status == "uncited":
                    self._refuse(ans, "uncited")                            # Gate 3
                elif g_out.blocked:
                    self._refuse(ans, g_out.reason)                         # output guardrail
                elif report.contradicted and block_duty:
                    self._refuse(ans, "duty_reversed")
                else:
                    ans.answer = g_out.text
                    ans.citations = filter_to_used(clean, build_citations(scored, clean))
                    ans.outline = outline(ans.answer, scored)
                    if g_out.text != clean:                                 # the report quotes sentences too
                        ans.citation_report = verify_citations(ans.answer, scored)
                if ans.refused:
                    ans.withheld_answer = redact_pii(clean)[0]              # for the audit log only, so the
                    ans.citation_report = CitationReport(report.status)     # report must not quote it either

        ans.latency_ms = tracer.finish()
        self._emit(ans, principal, [s.chunk.chunk_id for s in scored], cache_hit=False)
        if key is not None:                  # after the audit write: never cache an unaudited answer
            self.cache.set(key, ans.to_dict())
        return ans

    def _emit(self, ans: Answer, principal, retrieved: list[str], cache_hit: bool) -> None:
        self.logger.log(self._record(ans, principal, retrieved, cache_hit))
        record_answer(ans, cache_hit)

    def _record(self, ans: Answer, principal, retrieved: list[str], cache_hit: bool = False) -> dict:
        return build_record(ans, principal, retrieved, cache_hit=cache_hit, versions={
            "app": __version__, "index": self.index_version(), "prompt": prompt_version(),
            "answer_config": answer_config()})

    @staticmethod
    def _refuse(ans: Answer, reason: str) -> None:
        ans.answer, ans.refused, ans.refusal_reason, ans.citations = REFUSAL_MESSAGE, True, reason, []
