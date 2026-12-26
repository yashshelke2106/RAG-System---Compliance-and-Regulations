import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag.llm import GenerationResult  # noqa: E402
from src.rag.observability import QueryLogger  # noqa: E402
from src.rag.schemas import Chunk, ScoredChunk, Usage  # noqa: E402

AML = Chunk("aml41", "EDD is required where the customer is a Politically Exposed Person.",
            "AML-Policy.pdf", "AML Policy", "§4.1", 2, ("aml_analyst",))
PRIV = Chunk("priv4", "A personal data breach shall be reported within 72 hours.",
             "Data-Retention-Privacy-Policy.pdf", "Data Retention Privacy Policy", "§4", 2,
             ("privacy_officer",))


class FakeRetriever:
    """Returns fixed chunks, honouring the principal like the real retriever."""

    def __init__(self, score=0.9, chunks=(AML,)):
        self._score, self._chunks = score, chunks

    def relevance(self, question, texts):
        words = set(question.lower().split())
        return [len(words & set(t.lower().split())) for t in texts]

    def terms(self, question, principal=None):
        return []

    def read_on(self, scored, principal=None):
        return scored

    def retrieve(self, question, top_k=None, principal=None, mode="hybrid_rerank", tracer=None, terms=None):
        from src.rag.access import can_access
        if self._score is None:
            return []
        return [ScoredChunk(c, self._score) for c in self._chunks if can_access(principal, c)]


def fake_gen(text):
    return lambda q, s: GenerationResult(text, Usage("fake-model", 100, 20, 0.0001))


@pytest.fixture
def logger(tmp_path):
    return QueryLogger(log_dir=tmp_path)
