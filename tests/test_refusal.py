"""Refusal-gate tests with a fake retriever/generator (no models needed)."""
from src.rag import pipeline as pipeline_mod
from src.rag.config import settings
from src.rag.pipeline import REFUSAL_MESSAGE, RAGPipeline
from tests.conftest import FakeRetriever, fake_gen


def test_refuses_when_no_hits(logger):
    ans = RAGPipeline(FakeRetriever(None), logger).answer("unrelated question about the moon")
    assert ans.refused and ans.answer == REFUSAL_MESSAGE
    assert ans.refusal_reason == "low_retrieval_score"


def test_refuses_below_threshold_without_calling_llm(logger, monkeypatch):
    def boom(q, s):
        raise AssertionError("generator must not be called on gate-1 refusal")
    monkeypatch.setattr(pipeline_mod, "generate", boom)
    ans = RAGPipeline(FakeRetriever(settings.refusal_threshold - 0.05), logger).answer("weak")
    assert ans.refused and ans.usage.input_tokens == 0


def test_answers_above_threshold(logger, monkeypatch):
    monkeypatch.setattr(pipeline_mod, "generate",
                        fake_gen("EDD is required where the customer is a Politically Exposed Person [1]."))
    ans = RAGPipeline(FakeRetriever(), logger).answer("What triggers EDD?")
    assert not ans.refused
    assert ans.citations and ans.citations[0].section == "§4.1"
    assert ans.citation_report.status == "verified"


def test_gate2_model_insufficient(logger, monkeypatch):
    monkeypatch.setattr(pipeline_mod, "generate", fake_gen("INSUFFICIENT_CONTEXT"))
    ans = RAGPipeline(FakeRetriever(), logger).answer("something not covered")
    assert ans.refused and ans.refusal_reason == "model_insufficient"


def test_uncited_answer_gets_no_citations(logger, monkeypatch):
    monkeypatch.setattr(pipeline_mod, "generate", fake_gen("EDD applies to PEPs."))
    ans = RAGPipeline(FakeRetriever(), logger).answer("What triggers EDD?")
    assert not ans.refused
    assert ans.citations == []                     # old code attached every source here
    assert ans.citation_report.status == "uncited"


def test_gate3_strict_citations(logger, monkeypatch):
    monkeypatch.setattr(pipeline_mod, "generate", fake_gen("EDD applies to PEPs."))
    monkeypatch.setattr(settings, "strict_citations", True)
    ans = RAGPipeline(FakeRetriever(), logger).answer("What triggers EDD?")
    assert ans.refused and ans.refusal_reason == "uncited"
