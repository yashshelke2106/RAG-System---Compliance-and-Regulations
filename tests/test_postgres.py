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
                                       "003_index_fingerprint.sql", "004_titles.sql", "005_seq.sql"]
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


def test_chunk_roundtrip(index, data_dir):
    """What comes back from Postgres cites, embeds and reranks exactly like what went in."""
    from src.rag.ingest import ingest_pdf

    index.sync(data_dir)
    stored = {c.chunk_id: c for c, _ in index.dense("enhanced due diligence", 500, SYSTEM)}
    for pdf in data_dir.glob("*.pdf"):
        for c in ingest_pdf(pdf):
            back = stored[c.chunk_id]
            assert (back.citation(), back.titled_text, back.page_end) == (c.citation(), c.titled_text, c.page_end)


def test_merged_pdf_is_searchable_by_publication(index, tmp_path, monkeypatch):
    """The compendium is three regulations in one file: "RBI" has to find RBI's rule, and
    renaming a publication in the manifest has to refresh the index."""
    import json

    from pypdf import PdfReader, PdfWriter

    d = tmp_path / "merged"
    d.mkdir()
    parts = sorted((ROOT / "tests" / "fixtures" / "sample_pdfs").glob("*.pdf"))[:2]
    writer, names = PdfWriter(), ["RBI Directions", "FATF Recommendations"]
    pages = [len(PdfReader(p).pages) for p in parts]
    for p in parts:
        writer.append(str(p))
    writer.write(str(d / "Compendium.pdf"))

    def manifest(titles):
        (d / "MANIFEST.json").write_text(json.dumps({"Compendium.pdf": {"source": [
            {"part": t, "pages": n} for t, n in zip(titles, pages)]}}))
    manifest(names)
    assert index.sync(d).added == ["Compendium.pdf"]
    hits = [c for c, _ in index.lexical("FATF", 50, SYSTEM)]
    assert hits and {c.doc_title for c in hits} == {"FATF Recommendations"}
    assert hits[0].page_offset == pages[0] and "FATF Recommendations" in hits[0].citation()
    monkeypatch.setattr(settings, "data_dir", d)
    listed = next(x for x in index.documents() if x["doc_id"] == "Compendium.pdf")
    assert listed["publications"] == [{"title": names[0], "first_page": 1, "pages": pages[0]},
                                      {"title": names[1], "first_page": pages[0] + 1, "pages": pages[1]}]
    assert index.sync(d).unchanged == ["Compendium.pdf"]
    manifest([names[0], "FATF Standards"])
    assert index.sync(d).updated == ["Compendium.pdf"]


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
    import pymupdf

    real = pymupdf.Page.get_text
    monkeypatch.setattr(pymupdf.Page, "get_text", lambda self, *a, **k: "\x00\x03" + real(self, *a, **k) + "\ud835")
    monkeypatch.setattr(settings, "chunk_size", 777)       # forces every file to be ingested again
    r = index.sync(data_dir)
    assert sorted(r.added + r.updated) == sorted(p.name for p in data_dir.glob("*.pdf")) and not r.unchanged
    assert index.n_chunks() > 0


def test_the_next_passage_and_the_words_follow_the_acl(index, monkeypatch, tmp_path):
    from src.rag.index import LocalIndex
    from src.rag.pg_store import _COLS, _row_to_chunk

    acl = tmp_path / "acl.json"
    acl.write_text('{"documents": {"default": ["*"], "AML-Policy.pdf": ["aml_analyst"]}}')
    monkeypatch.setattr(settings, "acl_file", acl)
    monkeypatch.setattr(settings, "chunk_size", 200)                 # so that sections take several passages
    monkeypatch.setattr(settings, "chunk_overlap", 30)
    index.sync(ROOT / "tests" / "fixtures" / "sample_pdfs", prune=True)
    with index.pool.connection() as conn:
        chunks = [_row_to_chunk(r) for r in conn.execute(f"SELECT {_COLS} FROM chunks ORDER BY doc_id, seq")]

    class Stored:                                   # the same passages in a local index
        pass
    Stored.chunks = chunks
    local = LocalIndex(faiss_store=object(), bm25_store=Stored)
    officer = Principal("p", frozenset({"privacy_officer"}))
    for reader in (SYSTEM, officer, None):
        got, want = index.following(chunks, reader), local.following(chunks, reader)
        assert {k: c.chunk_id for k, c in got.items()} == {k: c.chunk_id for k, c in want.items()}
        assert index.words(reader) == local.words(reader)
    assert index.following(chunks, SYSTEM).keys() > index.following(chunks, officer).keys()
    assert not index.words(None) and len(index.words(officer)) < len(index.words(SYSTEM))
