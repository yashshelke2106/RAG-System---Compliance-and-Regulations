"""Per-request latency, token and cost logging, plus an audit trail.

Every pipeline call produces one JSON line in storage/logs/queries.jsonl:

    {"request_id": ..., "ts": ..., "user_id": ..., "roles": [...],
     "latency_ms": {"dense": .., "bm25": .., "fusion": .., "rerank": ..,
                    "generate": .., "citation_check": .., "total": ..},
     "usage": {"model": .., "input_tokens": .., "output_tokens": .., "cost_usd": ..},
     "refused": .., "refusal_reason": .., "top_score": ..,
     "retrieved": [chunk ids], "cited": ["AML-Policy.pdf §4.1", ...],
     "citation_status": ..}

The same file is the audit log (who asked what, and which sources they were
shown), which is what a compliance reviewer actually asks for.
`summarize()` turns it into p50/p95 latency per stage, refusal rate and spend.
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .config import settings

_LOG_FILE = "queries.jsonl"


class Tracer:
    """Collects wall-clock timings for named pipeline stages."""

    def __init__(self) -> None:
        self.request_id = uuid.uuid4().hex[:12]
        self.timings: dict[str, float] = {}
        self._t0 = time.perf_counter()

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        t = time.perf_counter()
        try:
            yield
        finally:
            self.timings[name] = self.timings.get(name, 0.0) + (time.perf_counter() - t) * 1000

    def finish(self) -> dict[str, float]:
        self.timings["total"] = (time.perf_counter() - self._t0) * 1000
        return {k: round(v, 2) for k, v in self.timings.items()}


class QueryLogger:
    def __init__(self, log_dir: Path | None = None, enabled: bool = True) -> None:
        self.path = Path(log_dir or settings.log_dir) / _LOG_FILE
        self.enabled = enabled
        self._lock = threading.Lock()

    def log(self, record: dict[str, Any]) -> None:
        if not self.enabled:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with open(self.path, encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]


def build_record(answer, principal, retrieved_ids: list[str]) -> dict[str, Any]:
    return {
        "request_id": answer.request_id,
        "ts": datetime.now(timezone.utc).isoformat(),
        "user_id": principal.user_id if principal else None,
        "roles": sorted(principal.roles) if principal else [],
        "question": answer.question if settings.log_question_text else None,
        "refused": answer.refused,
        "refusal_reason": answer.refusal_reason,
        "top_score": round(answer.top_score, 4),
        "retrieved": retrieved_ids,
        "cited": [f"{c.doc_id} {c.section}" for c in answer.citations],
        "citation_status": answer.citation_report.status if answer.citation_report else None,
        "latency_ms": answer.latency_ms,
        "usage": asdict(answer.usage),
    }


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    idx = min(len(v) - 1, max(0, round(p / 100 * (len(v) - 1))))
    return round(v[idx], 2)


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"queries": 0}
    stages: dict[str, list[float]] = {}
    for r in records:
        for k, v in (r.get("latency_ms") or {}).items():
            stages.setdefault(k, []).append(float(v))
    costs = [r["usage"]["cost_usd"] for r in records if r.get("usage", {}).get("cost_usd") is not None]
    reasons: dict[str, int] = {}
    for r in records:
        if r.get("refused"):
            reasons[r.get("refusal_reason") or "unknown"] = reasons.get(r.get("refusal_reason") or "unknown", 0) + 1
    answered = [r for r in records if not r.get("refused")]
    return {
        "queries": len(records),
        "refusal_rate": round(sum(1 for r in records if r.get("refused")) / len(records), 3),
        "refusals_by_reason": reasons,
        "latency_ms": {k: {"p50": _pct(v, 50), "p95": _pct(v, 95)} for k, v in stages.items()},
        "tokens": {
            "input": sum(r.get("usage", {}).get("input_tokens", 0) for r in records),
            "output": sum(r.get("usage", {}).get("output_tokens", 0) for r in records),
        },
        "cost_usd": {
            "total": round(sum(costs), 6) if costs else None,
            "per_answered_query": round(sum(costs) / len(answered), 6) if costs and answered else None,
            "priced_queries": len(costs),
        },
        "citation_status": {
            s: sum(1 for r in answered if r.get("citation_status") == s)
            for s in ("verified", "partial", "uncited")
        },
    }
