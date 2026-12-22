"""Integration tests against a real Postgres + pgvector (run in CI's service container).

    DATABASE_URL=postgresql://postgres@localhost:5432/crag_test pytest -m integration
"""
import hashlib
import os
import shutil

import numpy as np
import pytest

from src.rag.access import SYSTEM, Principal
from src.rag.config import ROOT, settings

pytestmark = pytest.mark.integration
URL = os.environ.get("TEST_DATABASE_URL") or os.environ.get("DATABASE_URL")
if not URL:
    pytest.skip("set TEST_DATABASE_URL to run Postgres integration tests", allow_module_level=True)

DIM = 64


def fake_embed(texts):
    """Deterministic hashed bag-of-words embedding: no model download needed."""
    out = np.zeros((len(texts), DIM), dtype="float32")
    for i, t in enumerate(texts):
        for w in t.lower().split():
            out[i, int(hashlib.md5(w.strip(".,?").encode()).hexdigest(), 16) % DIM] += 1
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(norms == 0, 1, norms)


@pytest.fixture(scope="module")
def index():
    import psycopg
    from pgvector.psycopg import register_vector
    from psycopg_pool import ConnectionPool

    from src.rag.db import migrate
    from src.rag.pg_store import PgIndex

    with psycopg.connect(URL, autocommit=True) as c:
        c.execute("DROP TABLE IF EXISTS audit_log, chunks, documents, schema_migrations CASCADE")
    assert migrate(URL, dim=DIM) == ["001_init.sql", "002_page_end.sql",
                                       "003_index_fingerprint.sql"]
    assert migrate(URL, dim=DIM) == []          # idempotent
    pool = ConnectionPool(URL, configure=lambda c: (register_vector(c), c.commit()), open=True)
    yield PgIndex(pool=pool, embed_texts=fake_embed, embed_query=lambda q: fake_embed([q])[0])
    pool.close()


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("raw")
    for f in (ROOT / "tests" / "fixtures" / "sample_pdfs").glob("*.pdf"):
        shutil.copy(f, d / f.name)
    return d


def test_sync_is_incremental(index, data_dir):
    r1 = index.sync(data_dir)
    assert len(r1.added) == 3 and index.n_chunks() > 0
    v1 = index.version()
    r2 = index.sync(data_dir)
    assert r2.unchanged == sorted(r1.added) and not r2.added and index.version() == v1


def test_settings_change_reingests_unchanged_pdfs(index, data_dir, monkeypatch):
    index.sync(data_dir)
    n, v = index.n_chunks(), index.version()
    assert index.matches_config()
    monkeypatch.setattr(settings, "chunk_size", 300)
    monkeypatch.setattr(settings, "chunk_overlap", 50)
    assert not index.matches_config()              # /ready reports this until ingest runs
    r = index.sync(data_dir)
    assert len(r.updated) == 3 and not r.unchanged
    assert index.n_chunks() > n and index.version() != v and index.matches_config()


def test_acl_enforced_in_sql(index, data_dir, monkeypatch, tmp_path):
    acl = tmp_path / "acl.json"
    acl.write_text('{"documents": {"default": ["*"], "Data-Retention-Privacy-Policy.pdf": ["privacy_officer"]}}')
    monkeypatch.setattr(settings, "acl_file", acl)
    index.sync(data_dir)
    analyst = Principal("a", frozenset({"aml_analyst"}))
    q = "personal data breach reported supervisory authority 72 hours"
    assert any(c.doc_id.startswith("Data-Retention") for c, _ in index.lexical(q, 10, SYSTEM))
    for search in (index.lexical, index.dense):
        assert all(not c.doc_id.startswith("Data-Retention") for c, _ in search(q, 50, analyst))
    assert index.dense(q, 10, None) == [] and index.lexical(q, 10, None) == []


def test_lexical_or_semantics_and_dense(index, data_dir):
    index.sync(data_dir)
    hits = index.lexical("How quickly must suspicious activity be reported?", 5, SYSTEM)
    assert hits and hits[0][0].section == "§5"
    assert index.dense("suspicious activity report compliance officer", 3, SYSTEM)


def test_acl_change_and_prune(index, data_dir, monkeypatch, tmp_path):
    index.sync(data_dir)
    v_before = index.version()
    acl = tmp_path / "acl.json"
    acl.write_text('{"documents": {"default": ["*"], "AML-Policy.pdf": ["auditor"]}}')
    monkeypatch.setattr(settings, "acl_file", acl)
    r = index.sync(data_dir)
    assert "AML-Policy.pdf" in r.acl_changed and index.version() != v_before
    auditor = Principal("x", frozenset({"auditor"}))
    assert any(c.doc_id == "AML-Policy.pdf" for c, _ in index.lexical("enhanced due diligence", 10, auditor))
    (data_dir / "KYC-Onboarding-Standard.pdf").unlink()
    assert index.sync(data_dir, prune=True).removed == ["KYC-Onboarding-Standard.pdf"]


def test_audit_log_roundtrip(index):
    from src.rag.observability import PgAuditLogger

    lg = PgAuditLogger(pool=index.pool)
    lg.log({"request_id": "r1", "user_id": "u", "roles": ["admin"], "latency_ms": {"total": 5},
            "usage": {"model": "m", "input_tokens": 1, "output_tokens": 1, "cost_usd": None}, "refused": False})
    assert lg.read()[0]["request_id"] == "r1"


def test_page_end_roundtrip(index, data_dir):
    index.sync(data_dir)
    hits = index.lexical("enhanced due diligence", 5, SYSTEM)
    assert hits and all(c.page_end >= c.page for c, _ in hits)


def test_audit_write_failure(index, monkeypatch):
    from src.rag.observability import AuditError, PgAuditLogger

    lg = PgAuditLogger(pool=index.pool)
    rec = {"request_id": "dup", "user_id": "u", "roles": []}
    lg.log(rec)
    monkeypatch.setattr(settings, "audit_fail_closed", False)
    lg.log(rec)                                    # duplicate: logged as an error, not silently dropped
    monkeypatch.setattr(settings, "audit_fail_closed", True)
    with pytest.raises(AuditError):
        lg.log(rec)


def test_pdf_with_control_characters_can_be_ingested(index, data_dir, monkeypatch):
    """Real PDFs contain NUL bytes, which Postgres refuses to store."""
    import fitz

    real = fitz.Page.get_text
    monkeypatch.setattr(fitz.Page, "get_text", lambda self, *a, **k: "\x00\x03" + real(self, *a, **k) + "\ud835")
    monkeypatch.setattr(settings, "chunk_size", 777)       # forces every file to be ingested again
    r = index.sync(data_dir)
    assert sorted(r.added + r.updated) == sorted(p.name for p in data_dir.glob("*.pdf")) and not r.unchanged
    assert index.n_chunks() > 0
