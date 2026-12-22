import pytest

from src.rag import pipeline as pipeline_mod
from src.rag.citations import verify_citations
from src.rag.pipeline import RAGPipeline
from src.rag.polarity import duty_conflict
from src.rag.schemas import Chunk, ScoredChunk
from tests.conftest import FakeRetriever, fake_gen

P = "Banks must file the report within 30 days but must not notify the customer."
REVERSED = [
    ("Banks must not open anonymous accounts.", "Banks must open anonymous accounts."),
    ("A bank may disclose the SAR to FinCEN.", "A bank must not disclose the SAR to FinCEN."),
    (P, "Banks must notify the customer."),
    ("No bank shall open an anonymous account.", "A bank may open an anonymous account."),
    ("Periodic updation is not required for low risk customers.",
     "Periodic updation is required for low risk customers."),
    ("Banks should verify the source of wealth of PEPs.", "Banks need not verify the source of wealth of PEPs."),
]
FAITHFUL = [
    (P, "Banks must not notify the customer."),
    (P, "Banks must file the report within 30 days."),
    ("No bank shall open an anonymous account.", "Banks are prohibited from opening an anonymous account."),
    ("A bank is required to file a SAR.", "A bank must file a SAR."),
    ("A bank may be required to file a CTR.", "A bank must file a CTR."),
    ("The customer shall not be required to furnish an additional OVD.",
     "The customer need not furnish an additional OVD."),
    ("There shall be no need for a fresh CDD exercise when a customer transfers an account.",
     "Banks are not required to repeat the CDD exercise when a customer transfers an account."),
    ("A bank is prohibited from maintaining an account for a foreign shell bank.119 An exception, however, permits a "
     "bank to maintain an account for a foreign shell bank that is a regulated affiliate.120 31 CFR 1010 also requires "
     "that a bank take reasonable steps.",
     "It is prohibited, except for a foreign shell bank that is a regulated affiliate."),
    ("Dynamic programming must not recompute subproblems.",
     "Dynamic programming can avoid recomputing subproblems."),
    ("Banks may rely on third parties. Banks shall not rely on third parties in high risk countries.",
     "Banks may rely on third parties."),
]


@pytest.mark.parametrize("source,answer", REVERSED)
def test_reversed_duty_is_caught(source, answer):
    assert duty_conflict(answer, [source])


@pytest.mark.parametrize("source,answer", FAITHFUL)
def test_faithful_paraphrase_passes(source, answer):
    assert duty_conflict(answer, [source]) is None


def test_reversed_answer_is_never_verified():
    scored = [ScoredChunk(Chunk("c", REVERSED[0][0], "d.pdf", "D", "§1", 1), 0.9)]
    r = verify_citations(REVERSED[0][1][:-1] + " [1].", scored)
    assert r.status == "partial" and r.contradicted[0]["source"] == "prohibit"
    r = verify_citations(REVERSED[0][1] + " [1]", scored)          # marker after the full stop: how models write it
    assert r.contradicted


def test_pipeline_withholds_reversed_answer(logger, monkeypatch):
    ch = Chunk("c", REVERSED[0][0], "d.pdf", "D", "§1", 1)
    monkeypatch.setattr(pipeline_mod, "generate", fake_gen("Banks must open anonymous accounts [1]."))
    ans = RAGPipeline(FakeRetriever(chunks=(ch,)), logger).answer("Can banks open anonymous accounts?")
    assert ans.refused and ans.refusal_reason == "duty_reversed"
    assert "anonymous" not in str(ans.to_dict()["answer"])
    assert "must open anonymous" in logger.read()[0]["withheld_answer"]      # kept for the reviewer
    monkeypatch.setenv("GUARD_DUTY_ACTION", "flag")
    ans = RAGPipeline(FakeRetriever(chunks=(ch,)), logger).answer("Can banks open anonymous accounts?")
    assert not ans.refused and "duty_reversed" in ans.guardrails
