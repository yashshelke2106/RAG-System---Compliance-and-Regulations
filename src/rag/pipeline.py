"""End-to-end RAG orchestration with a three-gate refusal policy.

Gate 1 (retrieval): best cross-encoder score < REFUSAL_THRESHOLD -> refuse
        without calling the generator (saves cost and latency).
Gate 2 (generation): the model emits INSUFFICIENT_CONTEXT -> refuse.
Gate 3 (citations, optional): STRICT_CITATIONS=true and the answer has no valid
        [n] citation -> refuse rather than return an unverifiable claim.

Access control happens in retrieval, so a user who can't see the relevant
document hits Gate 1 and gets the same refusal as an out-of-corpus question.

Guardrails (guardrails.py) run before retrieval (prompt injection -> block,
PII -> redact) and after generation (figures not in the cited passages ->
block, prompt leakage -> block, PII -> redact).

Answers are cached per (question, roles, index version, model). Every call,
cached or not, is timed, exported to Prometheus and written to the audit log.
"""
from __future__ import annotations

import time

from .access import SYSTEM, Principal
from .cache import AnswerCache, cache_key
from .citations import build_citations, filter_to_used, strip_invalid_markers, verify_citations
from .config import settings
from .guardrails import check_input, check_output
from .hybrid_retriever import HybridRetriever
from .llm import INSUFFICIENT, GenerationError, generate, model_name
from .observability import Tracer, build_record, get_logger
from .schemas import Answer, Usage
from .telemetry import record_answer

REFUSAL_MESSAGE = (
    "I can't answer that from the provided corpus. No document section in the "
    "knowledge base sufficiently addresses this question, so I won't guess. "
    "Please add a relevant source or rephrase the question."
)
BLOCKED_MESSAGE = (
    "I can only answer questions about the compliance documents in the knowledge base, "
    "and this request can't be processed. Please rephrase it as a question about policy content."
)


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
               principal: Principal | None = SYSTEM) -> Answer:
        tracer = Tracer()
        with tracer.stage("input_guard"):
            g_in = check_input(question)
        question = g_in.text            # PII-redacted from here on: retrieval, LLM, cache, logs
        if g_in.blocked:
            ans = Answer(question=question, answer=BLOCKED_MESSAGE, refused=True,
                         refusal_reason=f"blocked_{g_in.reason}", request_id=tracer.request_id,
                         guardrails=g_in.triggered)
            ans.latency_ms = tracer.finish()
            self._emit(ans, principal, [], cache_hit=False)
            return ans
        key = None
        if self.cache is not None and principal is not None:
            key = cache_key(question, principal.roles, self.index_version(), model_name(), top_k)
            hit = self.cache.get(key)
            if hit is not None:
                ans = Answer.from_dict(hit)
                ans.question, ans.request_id, ans.usage = question, tracer.request_id, Usage(ans.usage.model)
                ans.latency_ms = tracer.finish()
                self._emit(ans, principal, [], cache_hit=True)
                return ans

        scored = self.retriever.retrieve(question, top_k=top_k, principal=principal, tracer=tracer)
        top_score = scored[0].score if scored else 0.0
        ans = Answer(question=question, answer="", refused=False, top_score=top_score,
                     request_id=tracer.request_id, guardrails=list(g_in.triggered))

        if not scored or top_score < settings.refusal_threshold:
            self._refuse(ans, "low_retrieval_score")                       # Gate 1
        else:
            try:
                with tracer.stage("generate"):
                    gen = generate(question, scored)
            except GenerationError:
                ans.refusal_reason, ans.latency_ms = "generation_error", tracer.finish()
                self.logger.log(build_record(ans, principal, [s.chunk.chunk_id for s in scored]))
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
                if settings.strict_citations and report.status == "uncited":
                    self._refuse(ans, "uncited")                            # Gate 3
                elif g_out.blocked:
                    self._refuse(ans, g_out.reason)                         # output guardrail
                else:
                    ans.answer = g_out.text
                    ans.citations = filter_to_used(clean, build_citations(scored))

        ans.latency_ms = tracer.finish()
        if key is not None:
            self.cache.set(key, ans.to_dict())
        self._emit(ans, principal, [s.chunk.chunk_id for s in scored], cache_hit=False)
        return ans

    def _emit(self, ans: Answer, principal, retrieved: list[str], cache_hit: bool) -> None:
        self.logger.log(build_record(ans, principal, retrieved, cache_hit=cache_hit))
        record_answer(ans, cache_hit)

    @staticmethod
    def _refuse(ans: Answer, reason: str) -> None:
        ans.answer, ans.refused, ans.refusal_reason, ans.citations = REFUSAL_MESSAGE, True, reason, []
