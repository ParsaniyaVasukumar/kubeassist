from evals.rejudge import agreement, needs_judging


def test_needs_judging_skips_abstentions_and_unanswerable():
    assert needs_judging({"type": "lookup", "answer": "x", "abstained": False})
    assert not needs_judging({"type": "lookup", "answer": "I don't know", "abstained": True})
    assert not needs_judging({"type": "unanswerable", "answer": "x", "abstained": False})
    assert not needs_judging({"type": "lookup", "question": "retrieval-only record"})


def test_agreement():
    recs = [
        {"orig_correctness": 1.0, "correctness": 1.0, "orig_faithfulness": 1.0, "faithfulness": 0.5},
        {"orig_correctness": 0.5, "correctness": 1.0, "orig_faithfulness": 1.0, "faithfulness": 1.0},
        {"orig_correctness": None, "correctness": 1.0, "orig_faithfulness": 1.0, "faithfulness": None},
    ]
    a = agreement(recs)
    assert a["correctness"]["n"] == 2 and a["correctness"]["exact_agreement"] == 0.5
    assert a["faithfulness"]["n"] == 2 and a["faithfulness"]["exact_agreement"] == 0.5
