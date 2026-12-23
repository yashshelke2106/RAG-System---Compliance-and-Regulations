"""OpenAI adapter behaviour with a fake client (no network, no key)."""
from types import SimpleNamespace as NS

import httpx
import pytest

from src.rag import llm
from src.rag.llm import GenerationError, OpenAIGenerator, estimate_cost, what_to_do, with_retries


class BadRequest(Exception):
    status_code = 400


def _resp(text, finish="stop", pin=400, pout=30):
    return NS(choices=[NS(message=NS(content=text), finish_reason=finish)],
              usage=NS(prompt_tokens=pin, completion_tokens=pout))


class FakeClient:
    def __init__(self, behaviours):
        self.calls, self._b = [], list(behaviours)
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **params):
        self.calls.append(dict(params))
        b = self._b.pop(0)
        if isinstance(b, Exception):
            raise b
        return b


def test_reasoning_model_params():
    g = OpenAIGenerator("gpt-5.4-mini", client=FakeClient([_resp("ok [1].")]))
    p = g.build_params("q")
    assert g.reasoning and p["reasoning_effort"] == "none" and p["max_completion_tokens"] >= 1024
    assert "temperature" not in p and "max_tokens" not in p


def test_classic_model_params():
    p = OpenAIGenerator("gpt-4.1-mini", client=FakeClient([])).build_params("q")
    assert p["temperature"] == 0 and "max_completion_tokens" in p and "reasoning_effort" not in p


def test_retries_without_rejected_param():
    c = FakeClient([BadRequest("Unsupported parameter: 'temperature' is not supported with this model"),
                    _resp("Answer [1].")])
    out = OpenAIGenerator("gpt-4.1-mini", client=c).generate("q")
    assert out.text == "Answer [1]." and "temperature" in c.calls[0] and "temperature" not in c.calls[1]


def test_gpt6_models_are_treated_as_reasoning_models_and_priced():
    for model, cost in (("gpt-6-luna", 0.6), ("gpt-6.1-terra", 6.0)):
        p = OpenAIGenerator(model, client=FakeClient([])).build_params("q")
        assert p["reasoning_effort"] == "none" and p["max_completion_tokens"] >= 1024 and "temperature" not in p
        assert estimate_cost(model, 1_000_000, 1_000_000) == cost


def test_empty_answer_from_exhausted_reasoning_budget_is_retried_uncapped():
    c = FakeClient([_resp("", finish="length", pout=2048), _resp("Within 24 hours [1].", pout=120)])
    out = OpenAIGenerator("gpt-5.4-mini", client=c).generate("q")
    assert out.text.startswith("Within 24 hours")
    assert "max_completion_tokens" in c.calls[0] and "max_completion_tokens" not in c.calls[1]


def test_persistent_empty_answer_raises_instead_of_fake_refusal():
    c = FakeClient([_resp("", finish="length"), _resp("", finish="length")])
    with pytest.raises(GenerationError):
        OpenAIGenerator("gpt-5.4-mini", client=c).generate("q")


def test_other_errors_propagate():
    class ServerErr(Exception):
        status_code = 500
    with pytest.raises(ServerErr):
        OpenAIGenerator("gpt-5.4-mini", client=FakeClient([ServerErr("boom")])).generate("q")


def test_cost_for_default_openai_model():
    assert estimate_cost("gpt-5.4-mini", 1_000_000, 1_000_000) == 5.25


@pytest.mark.parametrize("status, code, kind, reason, calls", [
    (429, "credit_balance_exhausted", "insufficient_quota", "credit", 1),       # retrying can't cure these
    (429, "project_spend_limit_exceeded", None, "credit", 1),
    (401, "invalid_api_key", "invalid_request_error", "key", 1),
    (403, "model_not_found", "invalid_request_error", "model", 1),
    (404, "model_not_found", "invalid_request_error", "model", 1),
    (400, "string_above_max_length", "invalid_request_error", "unavailable", 1),
    (429, "rate_limit_exceeded", "requests", "busy", 3),                        # these can pass
    (503, "server_is_overloaded", "service_unavailable_error", "busy", 3),
    (None, None, None, "network", 3),
])
def test_a_failed_call_says_why_and_is_retried_only_if_that_helps(status, code, kind, reason, calls):
    openai = pytest.importorskip("openai")
    seen = []

    def reply(request):
        seen.append(request)
        if status is None:
            raise httpx.ConnectError("no route to host")
        # The usual rate-limit text names the billing page, which must not be taken for "no credit".
        text = "Limit reached. You can raise it by adding a payment method at https://platform.openai.com/account/billing."
        return httpx.Response(status, json={"error": {"message": text, "type": kind, "param": None, "code": code}})
    client = openai.OpenAI(api_key="x", max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(reply)))
    generator = OpenAIGenerator("gpt-6-luna", client=client)
    with pytest.raises(GenerationError) as e:
        with_retries(lambda: generator.generate("q"), retries=2, sleep=lambda s: None)
    assert e.value.reason == reason and len(seen) == calls


def test_a_missing_key_is_reported_as_such(monkeypatch):
    def start():
        raise RuntimeError("The api_key client option must be set")
    monkeypatch.setattr(llm, "get_generator", start)
    with pytest.raises(GenerationError) as e:
        llm.generate("q", [])
    assert e.value.reason == "key"


def test_what_to_do_names_the_place_to_go(monkeypatch):
    monkeypatch.setattr(llm.settings, "llm_backend", "openai")
    monkeypatch.setattr(llm.settings, "llm_model", "gpt-6-luna")
    assert "https://platform.openai.com/settings/organization/billing" in what_to_do("credit")
    assert "gpt-6-luna" in what_to_do("model")
    assert not [r for r in llm.WHAT_TO_DO if "{" in what_to_do(r)]
