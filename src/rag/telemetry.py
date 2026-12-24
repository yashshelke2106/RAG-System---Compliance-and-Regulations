"""Structured JSON logging, request-id propagation and Prometheus metrics."""
from __future__ import annotations

import contextvars
import json
import logging
import sys
import time

from prometheus_client import CollectorRegistry, Counter, Histogram

request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("request_id", default=None)
# X-Request-ID as sent by the caller: kept for correlation, never used as our own id.
client_request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("client_request_id", default=None)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "request_id": request_id_var.get(),
            "client_request_id": client_request_id_var.get(),
        }
        for k in ("user_id", "path", "status", "duration_ms", "method", "doc_id", "page"):
            if hasattr(record, k):
                out[k] = getattr(record, k)
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out, default=str)


def setup_logging(level: str = "INFO", json_logs: bool = True) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter() if json_logs else logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
    for noisy in ("httpx", "urllib3", "sentence_transformers", "transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


REGISTRY = CollectorRegistry()
QUERIES = Counter("crag_queries_total", "Queries by outcome", ["outcome", "reason"], registry=REGISTRY)
STAGE_LATENCY = Histogram(
    "crag_stage_latency_seconds", "Pipeline stage latency", ["stage"], registry=REGISTRY,
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30),
)
TOKENS = Counter("crag_llm_tokens_total", "LLM tokens", ["model", "direction"], registry=REGISTRY)
COST = Counter("crag_llm_cost_usd_total", "Estimated LLM spend (USD)", ["model"], registry=REGISTRY)
CACHE = Counter("crag_cache_total", "Answer cache lookups", ["result"], registry=REGISTRY)
RATE_LIMITED = Counter("crag_rate_limited_total", "Requests rejected by the rate limiter", registry=REGISTRY)
CITATIONS = Counter("crag_citation_status_total", "Citation status of answers", ["status"], registry=REGISTRY)
HTTP = Histogram("crag_http_request_seconds", "HTTP request latency", ["method", "route", "status"], registry=REGISTRY)


def record_answer(ans, cache_hit: bool) -> None:
    QUERIES.labels("refused" if ans.refused else "answered" if ans.mode == "answer" else "passages",
                   ans.refusal_reason or "").inc()
    CACHE.labels("hit" if cache_hit else "miss").inc()
    if cache_hit:
        return
    for stage, ms in ans.latency_ms.items():
        STAGE_LATENCY.labels(stage).observe(ms / 1000)
    u = ans.usage
    if u.model:
        TOKENS.labels(u.model, "input").inc(u.input_tokens)
        TOKENS.labels(u.model, "output").inc(u.output_tokens)
        if u.cost_usd:
            COST.labels(u.model).inc(u.cost_usd)
    if ans.citation_report:
        CITATIONS.labels(ans.citation_report.status).inc()
