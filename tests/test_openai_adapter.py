"""OpenAI adapter behaviour with a fake client (no network, no key)."""
from types import SimpleNamespace as NS

import pytest

from src.rag.llm import GenerationError, OpenAIGenerator, estimate_cost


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
