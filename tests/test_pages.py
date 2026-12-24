"""Showing the cited page: the right words marked, on the right page, only to those allowed to see it."""
import sys

import pytest
from fastapi.testclient import TestClient

from src.rag import api, pages
from src.rag.bm25_store import BM25Store
from src.rag.cache import RateLimiter
from src.rag.citations import key_sentences, outline
from src.rag.config import ROOT, settings
from src.rag.index import LocalIndex
from src.rag.ingest import ingest_pdf
from src.rag.pipeline import RAGPipeline
from src.rag.schemas import Chunk, ScoredChunk
from tests.conftest import FakeRetriever

pymupdf = pytest.importorskip("pymupdf")
PDFS = ROOT / "tests" / "fixtures" / "sample_pdfs"
ACL = {"default": ["*"], "AML-Policy.pdf": ["aml_analyst"], "Data-Retention-Privacy-Policy.pdf": ["privacy_officer"]}
AML, PRIVACY = {"X-API-Key": "demo-aml-key"}, {"X-API-Key": "demo-privacy-key"}
RULE = "Complaints shall be acknowledged on receipt and resolved within 30 calendar days."


@pytest.fixture
def client(logger, monkeypatch):
    store = BM25Store()
    store.build([c for f in sorted(PDFS.glob("*.pdf")) for c in ingest_pdf(f, ACL)])
    retriever = FakeRetriever()
    retriever.index = LocalIndex(faiss_store=object(), bm25_store=store)
    monkeypatch.setattr(settings, "data_dir", PDFS)
    api.app.dependency_overrides[api.get_pipeline] = lambda: RAGPipeline(retriever, logger)
    api._state["users"] = None
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def make_pdf(path, *texts):
    doc = pymupdf.open()
    for t in texts:
        doc.new_page().insert_textbox(pymupdf.Rect(72, 72, 520, 780), t, fontsize=11)
    doc.save(str(path))
    return path


def marked_text(path, page, boxes):
    with pymupdf.open(str(path)) as doc:
        pg = doc[page - 1]
        f = pages._frame(pg)
        clips = [pymupdf.Rect(f.x0 + x0 * f.width, f.y0 + y0 * f.height, f.x0 + x1 * f.width, f.y0 + y1 * f.height)
                 for x0, y0, x1, y1 in boxes]
        return " ".join(" ".join(pg.get_textbox(c).split()) for c in clips)


def test_documents_and_pages_follow_the_role(client, caplog):
    caplog.set_level("INFO", logger="crag.api")
    mine = {d["doc_id"]: d for d in client.get("/v1/documents", headers=AML).json()}
    assert "AML-Policy.pdf" in mine and "Data-Retention-Privacy-Policy.pdf" not in mine
    assert mine["AML-Policy.pdf"]["publications"] == [{"title": "AML Policy", "first_page": 1, "pages": 2}]
    r = client.get("/v1/pages/AML-Policy.pdf/1", headers=AML)
    assert r.status_code == 200 and r.content.startswith(b"\x89PNG") and r.headers["cache-control"] == "no-store"
    assert client.get("/v1/pages/AML-Policy.pdf/1").status_code == 401
    opened = [(r.user_id, r.doc_id, r.page) for r in caplog.records if r.message == "page opened"]
    assert opened == [("aml.analyst", "AML-Policy.pdf", 1)]


def test_documents_list_the_publications_inside_a_merged_pdf(tmp_path, monkeypatch):
    store = BM25Store()
    store.build([Chunk("a", "Banks keep records.", "C.pdf", "US Manual", "§1", 2),
                 Chunk("b", "The bank shall verify identity.", "C.pdf", "RBI Directions", "§1", 6, page_end=7, page_offset=5)])
    monkeypatch.setattr(settings, "data_dir", tmp_path)

    def listed():
        return LocalIndex(faiss_store=object(), bm25_store=store).documents()[0]["publications"]
    assert listed() == [{"title": "US Manual", "first_page": 1, "pages": 2},            # as far as it was indexed
                        {"title": "RBI Directions", "first_page": 6, "pages": 2}]
    (tmp_path / "MANIFEST.json").write_text(
        '{"C.pdf": {"source": [{"part": "US Manual", "pages": 5}, {"part": "RBI Directions", "pages": 9}]}}')
    assert [p["pages"] for p in listed()] == [5, 9]


def test_a_restricted_page_looks_like_one_that_does_not_exist(client):
    restricted = client.get("/v1/pages/AML-Policy.pdf/1", headers=PRIVACY)
    missing = client.get("/v1/pages/No-Such-File.pdf/1", headers=PRIVACY)
    assert restricted.status_code == missing.status_code == 404 and restricted.json() == missing.json()
    body = {"doc_id": "AML-Policy.pdf", "page": 1, "quotes": ["enhanced due diligence"]}
    assert client.post("/v1/locate", json=body, headers=PRIVACY).status_code == 404


def test_without_pymupdf_the_rest_still_works(client, monkeypatch):
    monkeypatch.setitem(sys.modules, "pymupdf", None)          # makes `import pymupdf` fail
    pages._page_count.cache_clear()
    assert client.get("/v1/pages/AML-Policy.pdf/1?width=333", headers=AML).status_code == 404
    listed = {d["doc_id"]: d for d in client.get("/v1/documents", headers=AML).json()}
    assert listed["AML-Policy.pdf"]["publications"][0]["pages"] == 2            # as far as it is indexed


def test_page_address_cannot_leave_the_corpus(client):
    for doc in ("..%2F..%2F..%2Fetc%2Fpasswd", "%2Fetc%2Fpasswd", "..%5C..%5C.env", "acl.json"):
        assert client.get(f"/v1/pages/{doc}/1", headers=AML).status_code == 404
    assert client.get("/v1/pages/AML-Policy.pdf/999", headers=AML).status_code == 404
    assert client.get("/v1/pages/AML-Policy.pdf/1?width=99999", headers=AML).status_code == 422


def test_marks_the_rule_not_a_phrase_that_resembles_it(tmp_path):
    """The passage ran over two pages, and the first one also says "within 30 calendar days"."""
    pdf = make_pdf(tmp_path / "a.pdf", "Where no direction is received within 30 calendar days from the date of reference, the hold ends.",
                   f"(ii) Nodal Officer details shall be displayed.\n(iii) {RULE}\n(iv) The bank shall maintain an MIS.")
    got = pages.locate(pdf, 1, 2, [RULE])
    assert got["page"] == 2 and set(got["marks"]) == {2}
    assert marked_text(pdf, 2, got["marks"][2]) == RULE


def test_marks_a_quote_that_runs_over_the_page_break(tmp_path):
    pdf = make_pdf(tmp_path / "b.pdf", "Other text first. Complaints shall be acknowledged on receipt",
                   "and resolved within 30 calendar days. Then something else.")
    got = pages.locate(pdf, 1, 2, [RULE])
    assert set(got["marks"]) == {1, 2}
    assert marked_text(pdf, 1, got["marks"][1]) + " " + marked_text(pdf, 2, got["marks"][2]) == RULE


def test_words_that_are_not_there_are_not_marked(tmp_path):
    pdf = make_pdf(tmp_path / "c.pdf", "An unrelated page about training.")
    assert pages.locate(pdf, 1, 1, [RULE]) == {"page": 1, "marks": {}}
    with pytest.raises(pages.PageUnavailable):
        pages.render(tmp_path / "gone.pdf", 1, 800)


def test_only_the_sentences_that_carry_the_claim_are_quoted():
    text = f"(8) If no direction arrives within 30 calendar days, the hold ends. (iii) {RULE} (iv) The bank shall keep an MIS."
    assert key_sentences(text, "The bank must acknowledge the complaint on receipt and resolve it within 30 calendar days [3].") \
        == [f"(iii) {RULE}"]
    steps = "(a) have systems to identify PEPs; (b) obtain senior management approval; and (c) establish the source of wealth. Unrelated."
    assert set(key_sentences(steps, "It needs systems to identify PEPs, senior management approval and the source of wealth [1].")) == {
        "(a) have systems to identify PEPs;", "(b) obtain senior management approval;", "(c) establish the source of wealth."}
    limits = "(1) credits in a year do not exceed one lakh; (2) Small accounts have these conditions: a photograph is needed."
    assert key_sentences(limits, "In a small account, credits in a year must not exceed one lakh [1].") == [
        "(1) credits in a year do not exceed one lakh;"]


def test_outline_says_which_sentence_rests_on_what():
    text = "Records are kept for five years. An Aadhaar number is not mandatory. It is needed for a subsidy."
    scored = [ScoredChunk(Chunk("c", text, "d.pdf", "D", "§1", 1), 0.9)]

    def statuses(answer):
        return [[(s["status"], s["markers"], s["sources"]) for s in p] for p in outline(answer, scored, 0.5)]
    assert outline("**Yes.** Records are kept for five years [1].", scored, 0.5) == [
        [{"text": "**Yes.** Records are kept for five years.", "markers": [1], "sources": [1], "status": "cited"}]]
    # The marker after the second sentence covers the first one too, but not what the passage doesn't say.
    assert statuses("No. An Aadhaar number is not mandatory. It is needed for a subsidy [1].") == [
        [("shared", [], [1]), ("cited", [1], [1])]]
    assert statuses("Ask the officer about penalties. Penalties reach ten million dollars [1].") == [
        [("uncited", [], []), ("weak", [1], [1])]]
    assert statuses("An Aadhaar number is not mandatory.\n\nIt is needed for a subsidy [1].") == [
        [("uncited", [], [])], [("cited", [1], [1])]]
    assert statuses("Two limits apply:\n1. Records are kept for five years [1].\n2. Records are kept [1].") == [
        [("lead", [], [])], [("cited", [1], [1])], [("cited", [1], [1])]]


def test_turning_pages_has_its_own_larger_allowance(client):
    limiter = RateLimiter(client=None, per_minute=1)
    api.app.dependency_overrides[api.get_limiter] = lambda: limiter
    codes = [client.get("/v1/pages/AML-Policy.pdf/1?width=120", headers=AML).status_code for _ in range(11)]
    assert codes == [200] * 10 + [429]
    assert limiter.hit("aml.analyst")[0]            # the question allowance is untouched


def test_dashboard_runs_no_inline_code_and_loads_nothing_from_elsewhere(client):
    r = client.get("/")
    assert "default-src 'none'" in r.headers["content-security-policy"]
    assert "<script>" not in r.text and "style=" not in r.text and "onclick=" not in r.text and "//" not in r.text.replace("://127", "")
    for asset, kind in (("app.js", "text/javascript"), ("app.css", "text/css"), ("fonts/anek-latin.woff2", "font/woff2")):
        got = client.get(f"/static/{asset}")
        assert got.status_code == 200 and got.headers["content-type"].startswith(kind)
        assert got.headers["cache-control"] == "no-cache"
    assert client.get("/static/..%2F.env.example").status_code == 404
