"""ACL is enforced in retrieval: restricted chunks never reach ranking, prompt or citations."""
from src.rag import pipeline as pipeline_mod
from src.rag.access import SYSTEM, Principal, UserDirectory, can_access, hash_key, roles_for_doc
from src.rag.bm25_store import BM25Store
from src.rag.pipeline import RAGPipeline
from tests.conftest import AML, PRIV, FakeRetriever, fake_gen

ANALYST = Principal("a", frozenset({"aml_analyst"}))
PRIVACY = Principal("p", frozenset({"privacy_officer"}))


def test_can_access_rules():
    assert can_access(ANALYST, AML) and not can_access(ANALYST, PRIV)
    assert can_access(SYSTEM, PRIV)                    # admin sees all
    assert not can_access(None, AML)                   # deny by default
    open_chunk = AML.__class__(**{**AML.__dict__, "allowed_roles": ("*",)})
    assert can_access(PRIVACY, open_chunk)


def test_bm25_filters_before_ranking():
    store = BM25Store()
    store.build([AML, PRIV])
    hits = store.search("personal data breach reported 72 hours", 5, allow=lambda c: can_access(ANALYST, c))
    assert all(c.doc_id != PRIV.doc_id for c, _ in hits)


def test_restricted_doc_is_indistinguishable_from_out_of_corpus(logger, monkeypatch):
    monkeypatch.setattr(pipeline_mod, "generate", fake_gen("72 hours [1]."))
    p = RAGPipeline(FakeRetriever(chunks=(PRIV,)), logger)
    denied = p.answer("Breach deadline?", principal=ANALYST)
    assert denied.refused and denied.refusal_reason == "low_retrieval_score" and denied.citations == []
    allowed = p.answer("Breach deadline?", principal=PRIVACY)
    assert not allowed.refused and allowed.citations[0].doc_id == PRIV.doc_id


def test_user_directory_hashed_keys(tmp_path):
    f = tmp_path / "users.json"
    f.write_text('{"users": {"%s": {"user_id": "u1", "roles": ["aml_analyst"]}}}' % hash_key("k1"))
    d = UserDirectory.load(f)
    assert d.authenticate("k1").roles == frozenset({"aml_analyst"})
    assert d.authenticate("wrong") is None and d.authenticate(None) is None
    assert "k1" not in f.read_text()


def test_acl_default():
    acl = {"default": ["*"], "AML-Policy.pdf": ["aml_analyst"]}
    assert roles_for_doc("AML-Policy.pdf", acl) == ("aml_analyst",)
    assert roles_for_doc("Other.pdf", acl) == ("*",)
