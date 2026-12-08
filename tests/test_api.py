from fastapi.testclient import TestClient

from src.rag import api, pipeline as pipeline_mod
from src.rag.pipeline import RAGPipeline
from tests.conftest import AML, PRIV, FakeRetriever, fake_gen


def _client(logger, monkeypatch):
    monkeypatch.setattr(pipeline_mod, "generate", fake_gen("Answer text [1]."))
    api.app.dependency_overrides[api.get_pipeline] = lambda: RAGPipeline(
        FakeRetriever(chunks=(AML, PRIV)), logger)
    return TestClient(api.app)


def test_requires_api_key(logger, monkeypatch):
    c = _client(logger, monkeypatch)
    assert c.post("/query", json={"question": "What triggers EDD?"}).status_code == 401
    assert c.post("/query", json={"question": "What triggers EDD?"},
                  headers={"X-API-Key": "nope"}).status_code == 401


def test_role_scoped_answer(logger, monkeypatch):
    c = _client(logger, monkeypatch)
    r = c.post("/query", json={"question": "What triggers EDD?"},
               headers={"X-API-Key": "demo-aml-key"}).json()
    assert {x["doc_id"] for x in r["citations"]} == {"AML-Policy.pdf"}
    assert r["request_id"] and "total" in r["latency_ms"]


def test_metrics_admin_only(logger, monkeypatch):
    c = _client(logger, monkeypatch)
    assert c.get("/metrics", headers={"X-API-Key": "demo-aml-key"}).status_code == 403
    assert c.get("/metrics", headers={"X-API-Key": "demo-admin-key"}).status_code == 200
