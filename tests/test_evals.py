import json
from pathlib import Path

from evals import metrics
from evals.run_eval import evaluate_one
from evals.validate_set import validate


def test_retrieval_metrics():
    assert metrics.retrieval_metrics(["a.md", "b.md", "c.md"], ["b.md"]) == (True, 0.5)
    assert metrics.retrieval_metrics(["a.md"], ["z.md"]) == (False, 0.0)


def test_is_abstain_handles_curly_apostrophe():
    assert metrics.is_abstain("I don't know based on the documentation.")
    assert metrics.is_abstain("I don\u2019t know.")
    assert not metrics.is_abstain("Use kubectl expose.")


def test_parse_json_tolerates_surrounding_text():
    out = metrics.parse_json('Sure!\n{"faithfulness": 1, "correctness": 0.5, "reason": "ok"}\nDone')
    assert out["correctness"] == 0.5
    assert metrics.parse_json("no json here") is None


def test_eval_set_is_valid():
    items = json.loads((Path("evals") / "eval_set.json").read_text(encoding="utf-8"))
    assert validate(items) == []
    assert len(items) >= 50


def _fake_system(answer_text):
    hits = [{"text": "ctx", "source": "a.md", "section": "", "score": 0.9},
            {"text": "ctx2", "source": "b.md", "section": "", "score": 0.8}]
    return {"retrieve": lambda q, k: hits, "answer": lambda q, k: {"answer": answer_text, "sources": hits}}


def test_evaluate_one_answerable_uses_judge():
    q = {"id": "q1", "type": "lookup", "question": "?", "reference_answer": "r", "expected_sources": ["b.md"]}
    fake_judge = lambda *a: {"faithfulness": 1.0, "correctness": 0.5, "judge_reason": "x"}
    rec = evaluate_one(q, _fake_system("An answer"), 5, judge_fn=fake_judge)
    assert rec["hit"] is True and rec["rr"] == 0.5
    assert rec["correctness"] == 0.5 and rec["abstained"] is False


def test_evaluate_one_false_abstain_scores_zero_without_judge():
    q = {"id": "q1", "type": "lookup", "question": "?", "reference_answer": "r", "expected_sources": ["a.md"]}
    def boom(*a):
        raise AssertionError("judge must not be called")
    rec = evaluate_one(q, _fake_system("I don't know based on the documentation."), 5, judge_fn=boom)
    assert rec["correctness"] == 0.0 and rec["abstained"] is True


def test_evaluate_one_unanswerable_and_retrieval_only():
    q = {"id": "q9", "type": "unanswerable", "question": "pizza?", "reference_answer": "idk", "expected_sources": []}
    rec = evaluate_one(q, _fake_system("I don't know based on the documentation."), 5)
    assert rec["abstained"] is True and "hit" not in rec
    ro = evaluate_one(q, _fake_system("x"), 5, retrieval_only=True)
    assert "answer" not in ro and ro["top_score"] == 0.9


def test_summarize():
    recs = [
        {"id": "1", "type": "lookup", "hit": True, "rr": 1.0, "correctness": 1.0, "faithfulness": 1.0, "abstained": False},
        {"id": "2", "type": "lookup", "hit": False, "rr": 0.0, "correctness": 0.0, "faithfulness": None, "abstained": True},
        {"id": "3", "type": "unanswerable", "abstained": True},
        {"id": "4", "type": "unanswerable", "abstained": False},
    ]
    s = metrics.summarize(recs)
    assert s["all"]["hit_rate"] == 0.5 and s["all"]["correctness"] == 0.5
    assert s["all"]["faithfulness"] == 1.0 and s["all"]["false_abstain"] == 0.5
    assert s["all"]["abstain_acc"] == 0.5
