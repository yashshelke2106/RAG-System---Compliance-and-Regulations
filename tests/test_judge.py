import json

import pytest

from eval import evaluate as ev
from eval.judge import Judge, verdict
from src.rag import pipeline as pipeline_mod
from src.rag.llm import GenerationResult
from src.rag.pipeline import RAGPipeline
from src.rag.schemas import Usage
from tests.conftest import FakeRetriever, fake_gen

ITEM = {"id": "q1", "question": "Deadline?", "type": "direct", "source": "us", "reference": "30 days.",
        "facts": ["30 days", "from detection"]}


class Scripted:
    """Stands in for the judge model: returns the queued replies in order."""
    model = "judge-x"

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return GenerationResult(self.replies.pop(0), Usage("judge-x", 10, 5, 0.001))


@pytest.mark.parametrize("facts,expected", [
    (["stated", "stated"], "correct"), (["stated", "missing"], "partial"),
    (["stated", "contradicted"], "wrong"), (["missing", "missing"], "wrong")])
def test_verdict_rule(facts, expected):
    assert verdict(facts) == expected


def test_grade_parses_fenced_json_and_retries_bad_output():
    j = Judge(Scripted("sorry", '```json\n{"facts": ["stated", "missing"]}\n```'))
    assert j.grade(ITEM, "30 days [1].")["verdict"] == "partial" and j.calls == 2


def test_unusable_judge_output_is_unscored_not_dropped():
    j = Judge(Scripted('{"facts": ["stated"]}', '{"facts": ["yes", "no"]}'))      # wrong length, wrong labels
    assert j.grade(ITEM, "x") is None


def test_calibration_flags_an_unreliable_judge():
    lenient = Judge(Scripted(*['{"facts": ["stated", "stated"]}'] * 2))
    r = lenient.calibrate([{"id": "q1", "answer": "a", "expect": "correct"},
                           {"id": "q1", "answer": "b", "expect": "wrong"}], {"q1": ITEM})
    assert r["agreement"] == 0.5 and not r["trusted"] and r["disagreements"][0]["got"] == "correct"


def test_answer_eval_counts_false_blocks(logger, monkeypatch, tmp_path):
    """An answer withheld by the number check but graded correct must show up as a false block."""
    items = [ITEM, {**ITEM, "id": "q2", "question": "Second?"}]
    monkeypatch.setattr(ev, "EVAL", {"in_corpus": items, "judge_calibration": {"cases": [
        {"id": "q1", "answer": "a", "expect": "correct"}]}})
    monkeypatch.setattr(ev, "OUT", tmp_path)
    good = "EDD is required where the customer is a Politically Exposed Person [1]."
    monkeypatch.setattr(pipeline_mod, "generate",
                        lambda q, s: fake_gen(good if q == "Deadline?" else "EDD covers 9 persons [1].")(q, s))
    ok = '{"facts": ["stated", "stated"]}'
    j = Judge(Scripted(ok, ok, '{"claims": [{"claim": "c", "supported": true}]}', ok))
    r = ev.answer_eval(RAGPipeline(FakeRetriever(), logger), j)
    assert r["verdicts"]["correct"] == 1 and r["verdicts"]["refused"] == 1
    assert r["false_blocks"] == ["q2"] and r["accuracy"] == 0.5 and r["faithfulness"] == 1.0
    assert "Politically Exposed" in j.generator.prompts[2]                    # judged on the passages it was given
    assert len([json.loads(x) for x in (tmp_path / "answers.jsonl").open()]) == 2
    assert "withheld 1 correct answers ['q2']" in "\n".join(ev.answers_markdown(r))


def test_eval_set_is_well_formed():
    items = {i["id"]: i for i in ev.EVAL["in_corpus"]}
    graded = [i for i in items.values() if i.get("facts")]
    assert len(items) == len(ev.EVAL["in_corpus"]) and len(graded) >= 44
    assert all(i["reference"] and i["gold"] and i["source"] for i in graded)
    cases = ev.EVAL["judge_calibration"]["cases"]
    assert {c["expect"] for c in cases} == {"correct", "partial", "wrong"} and all(items[c["id"]]["facts"] for c in cases)
