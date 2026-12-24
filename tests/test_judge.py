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
    held = ev.EVAL["held_out"]
    assert len(held["in_corpus"]) == 36 and all(i["facts"] and i["gold"] and i["evidence"] for i in held["in_corpus"])
    everything = ev.EVAL["in_corpus"] + ev.EVAL["out_of_corpus"] + held["in_corpus"] + held["out_of_corpus"]
    assert len({i["id"] for i in everything}) == len({i["question"].lower() for i in everything}) == len(everything)


def test_held_out_answers_are_graded_and_reported_apart(logger, monkeypatch, tmp_path):
    item = {"id": "h1", "question": "Deadline?", "type": "direct", "source": "us", "facts": ["a"], "reference": "r",
            "gold": [{"doc": "AML-Policy.pdf", "pages": [2]}], "evidence": ["Politically Exposed Person"]}
    monkeypatch.setattr(ev, "OUT", tmp_path)
    monkeypatch.setattr(pipeline_mod, "generate", fake_gen("EDD is required for a Politically Exposed Person [1]."))
    pipeline = RAGPipeline(FakeRetriever(), logger)
    judge = Judge(Scripted('{"facts": ["stated"]}', '{"claims": [{"claim": "c", "supported": true}]}'))
    h = {"retrieval": ev.retrieval_eval(FakeRetriever(), ("hybrid_rerank",), [item]),
         "end_to_end": ev.end_to_end_eval(pipeline, [item], []),
         "answers": ev.answer_eval(pipeline, judge, [item], "held.jsonl")}
    r = h["retrieval"]["hybrid_rerank"]
    assert (r["n"], r["complete_evidence"], h["answers"]["accuracy"]) == (1, 1.0, 1.0)
    assert h["end_to_end"]["citation_precision"] == 1.0 and (tmp_path / "held.jsonl").exists()
    md = "\n".join(ev.held_out_markdown(h))
    assert "Answer quality on held-out questions" in md and "graded in advance" not in md


def test_a_dead_key_stops_the_evaluation_before_the_slow_part(monkeypatch, tmp_path):
    def refuse(_prompt):
        raise RuntimeError("401 - Your API key has been invalidated.")
    monkeypatch.setattr(ev, "OUT", tmp_path / "results")
    monkeypatch.setattr(ev, "writer", lambda: "OpenAI")
    monkeypatch.setattr(ev, "get_generator", lambda: type("G", (), {"generate": staticmethod(refuse)}))
    monkeypatch.setattr(ev, "HybridRetriever", lambda: pytest.fail("the search was started"))
    monkeypatch.setattr("sys.argv", ["evaluate", "--held-out"])
    with pytest.raises(SystemExit, match="The answering model doesn't work"):
        ev.main()
    assert not (tmp_path / "results").exists()                                # earlier results are untouched
