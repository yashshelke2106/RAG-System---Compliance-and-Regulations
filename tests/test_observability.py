from src.rag import pipeline as pipeline_mod
from src.rag.llm import estimate_cost
from src.rag.observability import Tracer, summarize
from src.rag.pipeline import RAGPipeline
from tests.conftest import FakeRetriever, fake_gen


def test_tracer_records_stages():
    t = Tracer()
    with t.stage("rerank"):
        pass
    out = t.finish()
    assert "rerank" in out and out["total"] >= out["rerank"]


def test_pipeline_writes_audit_and_cost_log(logger, monkeypatch):
    monkeypatch.setattr(pipeline_mod, "generate",
                        fake_gen("EDD is required where the customer is a Politically Exposed Person [1]."))
    p = RAGPipeline(FakeRetriever(), logger)
    p.answer("What triggers EDD?")
    p.answer("moon?", principal=None)      # unauthenticated -> sees nothing -> refused
    recs = logger.read()
    assert len(recs) == 2
    assert recs[0]["usage"]["input_tokens"] == 100 and recs[0]["cited"] == ["AML-Policy.pdf §4.1"]
    assert "generate" in recs[0]["latency_ms"] and "total" in recs[0]["latency_ms"]
    s = summarize(recs)
    assert s["queries"] == 2 and s["refusal_rate"] == 0.5
    assert s["cost_usd"]["total"] == 0.0001
    assert s["latency_ms"]["total"]["p95"] >= s["latency_ms"]["total"]["p50"]


def test_cost_unknown_price_is_none():
    assert estimate_cost("some-unpriced-model", 1000, 100) is None
    assert estimate_cost("google/flan-t5-base", 1000, 100) == 0.0


def test_audit_record_reconstructs_the_answer(logger, monkeypatch):
    text = "EDD is required where the customer is a Politically Exposed Person [1]."
    monkeypatch.setattr(pipeline_mod, "generate", fake_gen(text))
    RAGPipeline(FakeRetriever(), logger).answer("What triggers EDD?")
    r = logger.read()[0]
    assert r["answer"] == text and "Politically Exposed" in r["citations"][0]["snippet"]
    assert set(r["versions"]) == {"app", "index", "prompt", "answer_config"} and r["guardrails"] == []


def test_passages_are_logged_but_do_not_count_as_answers(logger, monkeypatch):
    monkeypatch.setattr(pipeline_mod, "generate", fake_gen("EDD is required for a Politically Exposed Person [1]."))
    pipeline = RAGPipeline(FakeRetriever(), logger)
    pipeline.answer("Is EDD required for a PEP?")
    pipeline.answer("Is EDD required for a PEP?", mode="passages")
    records = logger.read()
    assert [r["mode"] for r in records] == ["answer", "passages"] and records[1]["citations"]
    assert summarize(records)["cost_usd"]["per_answered_query"] == 0.0001             # not halved by the free one
