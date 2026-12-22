"""Refusal-gate tests with a fake retriever/generator (no models needed)."""
import pytest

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


def test_a_withheld_answer_is_not_returned_in_the_citation_report(logger, monkeypatch):
    """The report quotes the answer's sentences, and the API returns the report."""
    monkeypatch.setattr(pipeline_mod, "generate",
                        fake_gen("EDD is not required for a Politically Exposed Person [1]. Fines reach 700 dollars."))
    ans = RAGPipeline(FakeRetriever(), logger).answer("Is EDD required for a PEP?")
    assert ans.refused and "700" in ans.withheld_answer
    assert "700" not in str(ans.to_dict()) and "not required" not in str(ans.to_dict())


def test_personal_data_is_taken_out_of_the_whole_reply(logger, monkeypatch):
    monkeypatch.setattr(pipeline_mod, "generate", fake_gen(
        "EDD is required where the customer is a Politically Exposed Person [1]. Write to officer@bank.example."))
    ans = RAGPipeline(FakeRetriever(), logger).answer("Is EDD required for a PEP?")
    assert not ans.refused and "officer@bank.example" not in str(ans.to_dict())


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


HEDGES = ["The passages do not specify whether a report is required. [1]",
          "Yes. The provided context doesn't say if the bank should continue. [1] The passages say nothing about alerts. [2]"]


@pytest.mark.parametrize("text", HEDGES)
def test_answer_that_only_says_what_is_missing_is_refused(logger, monkeypatch, text):
    """Both wrong answers in the first full run read like this: no answer, but shown as one."""
    monkeypatch.setattr(pipeline_mod, "generate", fake_gen(text))
    ans = RAGPipeline(FakeRetriever(), logger).answer("Must the bank file a report?")
    assert ans.refused and ans.refusal_reason == "model_hedged" and ans.answer == REFUSAL_MESSAGE


def test_answer_that_also_names_a_gap_is_kept(logger, monkeypatch):
    text = "EDD is required where the customer is a Politically Exposed Person [1]. The passages do not specify a deadline [1]."
    monkeypatch.setattr(pipeline_mod, "generate", fake_gen(text))
    assert not RAGPipeline(FakeRetriever(), logger).answer("When is EDD required, and by when?").refused
