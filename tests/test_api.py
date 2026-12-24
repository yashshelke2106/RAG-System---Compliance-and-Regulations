import pytest
from fastapi.testclient import TestClient

from src.rag import api, llm
from src.rag import pipeline as pipeline_mod
from src.rag.access import mint_jwt
from src.rag.cache import RateLimiter
from src.rag.config import settings
from src.rag.llm import GenerationError
from src.rag.pipeline import RAGPipeline
from tests.conftest import AML, PRIV, FakeRetriever, fake_gen

SECRET = "x" * 40


@pytest.fixture
def client(logger, monkeypatch):
    monkeypatch.setattr(pipeline_mod, "generate", fake_gen("Answer text [1]."))
    monkeypatch.setattr(settings, "jwt_secret", SECRET)
    api.app.dependency_overrides[api.get_pipeline] = lambda: RAGPipeline(
        FakeRetriever(chunks=(AML, PRIV)), logger)
    api.app.dependency_overrides[api.get_limiter] = lambda: RateLimiter(client=None, per_minute=1000)
    api._state["users"] = None
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def _q(c, headers, question="What triggers EDD?"):
    return c.post("/v1/query", json={"question": question}, headers=headers)


def test_requires_credentials(client):
    assert _q(client, {}).status_code == 401
    assert _q(client, {"X-API-Key": "nope"}).status_code == 401
    assert _q(client, {"Authorization": "Bearer not.a.jwt"}).status_code == 401


def test_role_scoped_answer_api_key(client):
    r = _q(client, {"X-API-Key": "demo-aml-key"})
    body = r.json()
    assert {x["doc_id"] for x in body["citations"]} == {"AML-Policy.pdf"}
    assert r.headers["X-Request-ID"] == body["request_id"]


def test_jwt_roles_scope_documents(client):
    tok = mint_jwt("priya", ["privacy_officer"])
    body = _q(client, {"Authorization": f"Bearer {tok}"}).json()
    assert {x["doc_id"] for x in body["citations"]} == {"Data-Retention-Privacy-Policy.pdf"}


def test_expired_and_wrong_audience_jwt_rejected(client, monkeypatch):
    assert _q(client, {"Authorization": f"Bearer {mint_jwt('u', ['admin'], ttl_s=-10)}"}).status_code == 401
    tok = mint_jwt("u", ["admin"])
    monkeypatch.setattr(settings, "jwt_audience", "other-service")
    assert _q(client, {"Authorization": f"Bearer {tok}"}).status_code == 401


def test_demo_keys_rejected_in_prod(client, monkeypatch):
    monkeypatch.setattr(settings, "env", "prod")
    assert _q(client, {"X-API-Key": "demo-admin-key"}).status_code == 401


def test_rate_limit_429(client):
    api.app.dependency_overrides[api.get_limiter] = lambda: _ONE
    h = {"X-API-Key": "demo-aml-key"}
    assert _q(client, h).status_code == 200
    r = _q(client, h)
    assert r.status_code == 429 and "Retry-After" in r.headers


_ONE = RateLimiter(client=None, per_minute=1)


def test_passages_only_and_what_the_server_can_do(client, monkeypatch):
    aml = {"X-API-Key": "demo-aml-key"}
    monkeypatch.setattr(settings, "llm_backend", "auto")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")
    assert client.get("/v1/modes").status_code == 401
    assert client.get("/v1/modes", headers=aml).json() == {
        "modes": ["answer", "passages"], "writer": "OpenAI", "uses_credit": True}
    monkeypatch.delenv("OPENAI_API_KEY")
    assert client.get("/v1/modes", headers=aml).json() == {"modes": ["passages"], "writer": None, "uses_credit": False}
    body = {"question": "Who is a politically exposed person?", "mode": "passages"}
    got = client.post("/v1/query", json=body, headers=aml).json()
    assert got["answer"] == "" and got["citations"][0]["quotes"] == [AML.text]
    assert client.post("/v1/query", json=body | {"mode": "summary"}, headers=aml).status_code == 422


def test_a_written_answer_without_a_model_says_what_to_set(client, monkeypatch):
    monkeypatch.setattr(pipeline_mod, "generate", llm.generate)
    monkeypatch.setattr(llm, "_instance", None)
    monkeypatch.setattr(settings, "llm_backend", "none")
    r = _q(client, {"X-API-Key": "demo-aml-key"})
    assert r.status_code == 503 and "can still show the passages" in r.json()["detail"]


def test_generation_failure_is_503(client, monkeypatch):
    def boom(q, s):
        raise GenerationError("upstream down")
    monkeypatch.setattr(pipeline_mod, "generate", boom)
    r = _q(client, {"X-API-Key": "demo-aml-key"})
    assert r.status_code == 503 and r.headers["Retry-After"]


def test_a_failure_says_what_to_do_but_not_to_production_users(client, logger, monkeypatch):
    def broke(q, s):
        raise GenerationError("429 credit_balance_exhausted", "credit")
    monkeypatch.setattr(pipeline_mod, "generate", broke)
    monkeypatch.setattr(settings, "llm_backend", "openai")
    r = _q(client, {"X-API-Key": "demo-aml-key"})
    assert r.status_code == 503 and "no credit left" in r.json()["detail"] and "Retry-After" not in r.headers
    assert logger.read()[-1]["error"] == "credit"
    monkeypatch.setattr(settings, "env", "prod")
    r = _q(client, {"Authorization": f"Bearer {mint_jwt('priya', ['aml_analyst'])}"})
    assert r.status_code == 503 and "credit" not in r.text


def test_admin_stats_and_metrics(client, monkeypatch):
    _q(client, {"X-API-Key": "demo-aml-key"})
    assert client.get("/admin/stats", headers={"X-API-Key": "demo-aml-key"}).status_code == 403
    assert client.get("/admin/stats", headers={"X-API-Key": "demo-admin-key"}).json()["queries"] >= 1
    assert "crag_queries_total" in client.get("/metrics").text
    monkeypatch.setenv("METRICS_TOKEN", "t0k")
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers={"Authorization": "Bearer t0k"}).status_code == 200


def test_validation_and_health(client):
    assert client.post("/v1/query", json={"question": "x" * 2000},
                       headers={"X-API-Key": "demo-aml-key"}).status_code == 422
    assert client.get("/health").json()["status"] == "ok"


def test_client_cannot_choose_the_audit_id(client, logger):
    h = {"X-API-Key": "demo-aml-key", "X-Request-ID": "same-id"}
    ids = {_q(client, h).json()["request_id"] for _ in range(2)}
    recs = logger.read()
    assert len(ids) == 2 and "same-id" not in ids
    assert {r["request_id"] for r in recs} == ids and {r["client_request_id"] for r in recs} == {"same-id"}


def test_unauditable_answer_is_not_released(client, monkeypatch):
    from src.rag.observability import AuditError

    class Down:
        def log(self, record):
            raise AuditError("db down")
    api.app.dependency_overrides[api.get_pipeline] = lambda: RAGPipeline(FakeRetriever(chunks=(AML,)), Down())
    r = _q(client, {"X-API-Key": "demo-aml-key"})
    assert r.status_code == 503 and "Answer text" not in r.text


@pytest.mark.parametrize("fails", [False, True])
def test_models_load_at_startup_not_on_the_first_question(logger, monkeypatch, fails):
    calls = []

    class Retriever(FakeRetriever):
        def warm_up(self):
            calls.append(1)
            if fails:
                raise OSError("model download failed")
    monkeypatch.setitem(api._state, "pipeline", RAGPipeline(Retriever(), logger))
    monkeypatch.setattr(api, "get_generator", lambda: calls.append(2))
    monkeypatch.setattr(api, "writer", lambda: "OpenAI")
    with TestClient(api.app) as c:              # runs the start-up code
        assert calls == ([1] if fails else [1, 2]) and c.get("/health").status_code == 200
