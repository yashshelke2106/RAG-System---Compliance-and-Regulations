"""What is added to the search: legal terms, spellings, and the passage that follows."""
import pickle

import pytest

from src.rag import pipeline as pipeline_mod
from src.rag.access import SYSTEM, Principal
from src.rag.bm25_store import BM25Store, tokenize
from src.rag.config import settings
from src.rag.hybrid_retriever import HybridRetriever
from src.rag.index import LocalIndex
from src.rag.pipeline import RAGPipeline
from src.rag.schemas import Chunk, ScoredChunk
from src.rag.wording import legal_terms, spellings, with_terms
from tests.conftest import AML, PRIV, FakeRetriever, fake_gen


def _chunk(n, text, section="§19", doc="rbi.pdf", roles=("*",)):
    return Chunk(f"{doc}-{n}", text, doc, "RBI Directions", section, n, roles)


def _index(*chunks):
    store = BM25Store()
    store.build(list(chunks))
    return LocalIndex(faiss_store=object(), bm25_store=store)


@pytest.mark.parametrize("question, terms", [
    ("Should the bank go on if the checks would alert the customer?", ["tip off"]),
    ("Can we warn our corporate customers?", ["tip off"]),
    ("Who is the real owner of a company?", ["beneficial owner"]),
    ("Is a politician high risk?", ["politically exposed person (PEP)"]),
    ("Is an NGO high risk?", ["non-profit organisation (NPO)"]),
    ("Must the bank avoid tip off if it would alert the customer?", []),              # already in the rule's words
    ("How do I alert the manager of a branch about a customer?", []),                 # too far apart
    ("How do you turn one string into another?", []),
])
def test_everyday_words_bring_the_legal_term(question, terms):
    assert legal_terms(question) == terms


def test_spelling_comes_from_the_documents():
    words = {"perceptron": 40, "customer": 900, "custody": 12, "insider": 3, "theorm": 1}
    assert spellings("what is a perceptromn", words) == ["perceptron"]
    assert spellings("which cusotmer", words) == ["customer"]                         # two letters swapped
    assert spellings("customer insiders", words) == []                                # right, and right with an ending
    assert spellings("the theorem", words) == []                                      # seen once: may be a misprint itself
    assert spellings("GST on gold, biryani", words) == []


def test_a_spelling_never_comes_from_a_document_the_reader_cannot_open():
    secret = _chunk(1, "Structuring structuring structuring.", doc="secret.pdf", roles=("aml_analyst",))
    index = _index(secret, _chunk(1, "Privacy notices.", doc="open.pdf"))
    retriever = HybridRetriever(index, reranker=object())
    assert retriever.terms("what is structurin", SYSTEM) == ["structuring"]
    assert retriever.terms("what is structurin", Principal("p", frozenset({"privacy_officer"}))) == []
    assert retriever.terms("what is structurin", None) == []


def test_the_following_passage_is_read_when_the_section_goes_on(monkeypatch):
    a, b, c, d = (_chunk(1, "The bank shall ask for:"), _chunk(2, "(a) the name;"), _chunk(3, "(b) the address."),
                  _chunk(4, "Records.", section="§20"))
    retriever = HybridRetriever(_index(a, b, c, d), reranker=object())
    found = [ScoredChunk(c, 0.9), ScoredChunk(a, 0.8)]
    assert [s.chunk.page for s in retriever.read_on(found)] == [3, 1, 2]              # §20 is another rule
    assert [s.chunk.page for s in retriever.read_on([ScoredChunk(a, 0.9), ScoredChunk(b, 0.8)])] == [1, 2, 3]
    monkeypatch.setattr(settings, "read_next_k", 1)
    assert [s.chunk.page for s in retriever.read_on(found)] == [3, 1]


def test_the_model_reads_the_question_as_asked_and_the_reply_says_what_was_added(logger, monkeypatch):
    seen = {}

    class Retriever(FakeRetriever):
        def terms(self, question, principal=None):
            return ["tip off"]

        def retrieve(self, question, terms=None, **kw):
            seen["search"] = with_terms(question, terms)
            return super().retrieve(question, **kw)

        def read_on(self, scored, principal=None):
            return [*scored, ScoredChunk(PRIV, 0.9)]

    def write(question, scored):
        seen["asked"], seen["read"] = question, [s.chunk for s in scored]
        return fake_gen("EDD is required for a Politically Exposed Person [1].")(question, scored)
    monkeypatch.setattr(pipeline_mod, "generate", write)
    ans = RAGPipeline(Retriever(), logger).answer("May we alert the PEP?")
    assert seen == {"search": "May we alert the PEP? (tip off)", "asked": "May we alert the PEP?", "read": [AML, PRIV]}
    assert ans.to_dict()["searched_also"] == ["tip off"] == logger.read()[0]["searched_also"]


def test_a_full_stop_is_not_part_of_a_word(tmp_path):
    assert tokenize("Tell the customer. See 10.5 and §42.") == ["tell", "the", "customer", "see", "10.5", "and", "§42"]
    store = BM25Store()
    store.build([_chunk(1, "one"), _chunk(2, "Never tell the customer."), _chunk(3, "three")])
    store.save(tmp_path)
    old = pickle.loads((tmp_path / "bm25.pkl").read_bytes())
    from rank_bm25 import BM25Okapi
    old["bm25"] = BM25Okapi([["one"], ["customer."], ["three"]])
    del old["words"]                                                                  # as saved up to v0.7
    (tmp_path / "bm25.pkl").write_bytes(pickle.dumps(old))
    assert [c.page for c, _ in BM25Store.load(tmp_path).search("customer", 3)] == [2]
