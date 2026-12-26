"""The page at "/", driven in a real browser. No models and no API key:

    pip install playwright && playwright install chromium
    pytest -q tests/test_web.py
"""
import os
import socket
import threading
import time

import pytest
import uvicorn

from src.rag import api
from src.rag import pipeline as pipeline_mod
from src.rag.access import can_access
from src.rag.bm25_store import BM25Store
from src.rag.cache import RateLimiter
from src.rag.config import ROOT, settings
from src.rag.index import LocalIndex
from src.rag.ingest import ingest_pdf
from src.rag.llm import GenerationError, GenerationResult
from src.rag.observability import QueryLogger
from src.rag.pipeline import RAGPipeline
from src.rag.schemas import ScoredChunk, Usage
from src.rag.wording import legal_terms

pytest.importorskip("pymupdf")
playwright = pytest.importorskip("playwright.sync_api")

PDFS = ROOT / "tests" / "fixtures" / "sample_pdfs"
ACL = {"default": ["*"], "AML-Policy.pdf": ["aml_analyst"], "Data-Retention-Privacy-Policy.pdf": ["privacy_officer"]}
EDD, RECORDS = "Who approves EDD, and who is a beneficial owner?", "How long are records kept?"
OWNER = "Who is the real owner of a company?"
NO_CREDIT = "What is asked when the account is empty?"
# question -> (words of the passages the search finds, what the model writes)
SCRIPT = {
    EDD: (["obtain senior management approval", "ultimately owns or controls 25 percent"],
          "The firm must obtain senior management approval before onboarding [1]. "
          "A **beneficial owner** ultimately owns or controls 25 percent or more of a legal entity customer [2]."),
    RECORDS: (["minimum of five years"], "CDD and EDD records are retained <img src=x> for <b>five years</b> [1]."),
    OWNER: (["ultimately owns or controls 25 percent"], "Whoever ultimately owns or controls 25 percent [1]."),
    NO_CREDIT: (["minimum of five years"], None),
}
asked = []                          # the questions that reached the language model


def write(question, _):
    asked.append(question)
    if SCRIPT[question][1] is None:
        raise GenerationError("429 credit_balance_exhausted", "credit")
    return GenerationResult(SCRIPT[question][1], Usage("fake", 100, 20, 0.0001))


class Retriever:
    def __init__(self, index):
        self.index = index

    def terms(self, question, _):
        return legal_terms(question)

    def read_on(self, scored, _):
        return scored

    def relevance(self, question, texts):
        return [any(w in t for w in SCRIPT[question][0]) for t in texts]

    def retrieve(self, question, principal=None, **_):
        words, _ = SCRIPT.get(question, ((), ""))
        found = [c for w in words for c in self.index.bm25.chunks if w in c.text and can_access(principal, c)]
        return [ScoredChunk(c, 0.9) for c in found]


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    store = BM25Store()
    store.build([c for f in sorted(PDFS.glob("*.pdf")) for c in ingest_pdf(f, ACL)])
    retriever = Retriever(LocalIndex(faiss_store=object(), bm25_store=store))
    pipeline = RAGPipeline(retriever, QueryLogger(log_dir=tmp_path_factory.mktemp("logs")))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    app = uvicorn.Server(uvicorn.Config(api.app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(settings, "data_dir", PDFS)
        patch.setattr(settings, "llm_backend", "openai")
        patch.setenv("OPENAI_API_KEY", "not-a-real-key")
        patch.setattr(pipeline_mod, "generate", write)
        patch.setitem(api.app.dependency_overrides, api.get_pipeline, lambda: pipeline)
        patch.setitem(api.app.dependency_overrides, api.get_limiter, lambda: RateLimiter(client=None, per_minute=1000))
        patch.setitem(api._state, "users", None)
        thread = threading.Thread(target=app.run, daemon=True)
        thread.start()
        while not app.started:
            time.sleep(0.05)
        yield f"http://127.0.0.1:{port}/"
        app.should_exit = True
        thread.join(5)


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as p:
        try:
            chromium = p.chromium.launch()
        except playwright.Error:
            if os.environ.get("CI"):
                raise
            pytest.skip("run: playwright install chromium")
        yield chromium
        chromium.close()


@pytest.fixture
def open_page(server, browser):
    """Opens "/" in a window of the given size; fails the test if the page logs an error."""
    errors, contexts = [], []

    def opened(width=1440, height=900):
        contexts.append(browser.new_context(viewport={"width": width, "height": height}))
        page = contexts[-1].new_page()
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("console", lambda m: errors.append(m.text)
                if m.type == "error" and "Failed to load resource" not in m.text else None)      # a 503 is no page error
        page.goto(server)
        page.wait_for_selector("#shelf li")
        return page
    yield opened
    for context in contexts:
        context.close()
    assert errors == []


def ask(page, question, outcome):
    page.fill("#question", question)
    page.press("#question", "Enter")
    page.wait_for_selector(f".turn:first-child.{outcome}")


def marked(page):
    return " ".join(page.locator(".answer .said.on").all_inner_texts())


def test_an_answer_opens_the_page_it_rests_on(open_page):
    page = open_page()
    ask(page, EDD, "answered")
    page.wait_for_selector(".marks i")
    assert "senior management approval" in marked(page) and "beneficial owner" not in marked(page)
    assert (page.inner_text("#page-title"), page.input_value("#page")) == ("AML Policy", "2")
    page.click(".answer .mark >> nth=1")
    page.wait_for_selector(".sheet img[alt^='Page 1 ']")
    assert "beneficial owner" in marked(page) and "senior management" not in marked(page)
    assert page.inner_text(".sheet b") == "2" and page.locator(".marks i").count() >= 1
    page.click("#next")
    page.wait_for_selector(".sheet img[alt^='Page 2 ']")
    assert page.locator(".marks i").count() == 0
    page.click("#to-quote")
    page.wait_for_selector(".marks i")


def test_a_refusal_says_why_and_marks_nothing(open_page):
    page = open_page()
    ask(page, EDD, "answered")
    page.wait_for_selector(".marks i")
    ask(page, "What is the capital of France?", "refused")
    assert "don't seem to cover this" in page.inner_text(".turn:first-child")
    assert page.locator(".on, .sheet").count() == 0


def test_a_failed_question_says_what_to_do(open_page):
    page = open_page()
    ask(page, NO_CREDIT, "failed")
    assert "no credit left" in page.inner_text(".problem") and page.is_visible(".turn >> text=Ask again")
    assert page.get_attribute(".problem a", "href") == "https://platform.openai.com/settings/organization/billing"


def test_the_page_says_what_else_it_searched_for(open_page):
    page = open_page()
    ask(page, OWNER, "answered")
    assert page.inner_text(".turn .hint") == "Also searched for: beneficial owner"


def test_one_question_both_ways(open_page):
    page = open_page()
    page.click("text=Passages only")
    before = len(asked)
    ask(page, EDD, "answered")
    page.wait_for_selector(".marks i")
    assert "senior management approval" in page.locator(".passages .said.on").all_inner_texts()[0]
    assert page.locator(".passages li").count() == 2 and len(asked) == before             # nothing was written
    page.click("text=Write an answer")
    page.wait_for_selector(".answer .said.on")
    page.click("text=Show the passages")
    page.wait_for_selector(".passages .said.on")
    page.click("text=Write an answer")
    page.wait_for_selector(".answer .said.on")
    assert asked[before:] == [EDD]                                                        # going back is free
    page.reload()
    page.wait_for_selector("#shelf li")
    assert page.is_checked("#modes [value=passages]")


def test_the_passages_are_there_when_no_answer_can_be_written(open_page, monkeypatch):
    page = open_page()
    ask(page, NO_CREDIT, "failed")
    page.click("text=Show the passages")
    page.wait_for_selector(".passages .said.on")
    monkeypatch.delenv("OPENAI_API_KEY")
    page.reload()
    page.wait_for_selector("#modes [value=answer]:disabled")
    assert "no API key" in page.inner_text("#mode-note")
    ask(page, EDD, "answered")
    assert page.is_visible(".passages") and page.locator("text=Write an answer").count() == 0


def test_a_role_sees_only_its_own_documents_and_answers(open_page):
    page = open_page()
    ask(page, EDD, "answered")
    page.select_option("#role", "demo-privacy-key")
    page.wait_for_selector("#shelf h3 >> text=Data Retention Privacy Policy")
    assert page.locator(".turn").count() == 0 and not page.is_visible("#viewer")
    ask(page, EDD, "refused")
    assert "AML Policy" not in page.inner_text("body")
    page.select_option("#role", "demo-aml-key")
    page.wait_for_selector(".turn.answered")


def test_text_from_people_and_models_is_never_read_as_html(open_page):
    page = open_page()
    ask(page, RECORDS, "answered")
    assert "<img src=x> for <b>five years</b>" in page.inner_text(".answer") and page.locator(".answer img, .answer b").count() == 0
    ask(page, "<img src=x> <b>What is CDD?</b>", "refused")
    assert page.inner_text(".turn:first-child h2") == "<img src=x> <b>What is CDD?</b>"


def test_on_a_phone_the_page_opens_over_the_answer(open_page):
    page = open_page(390, 844)
    ask(page, EDD, "answered")
    assert not page.is_visible("#viewer")
    page.click(".answer .mark >> nth=0")
    page.wait_for_selector("#viewer:modal .marks i")
    assert "obtain senior management approval" in page.inner_text("#paper blockquote")
    page.keyboard.press("Escape")
    assert not page.is_visible("#viewer")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
