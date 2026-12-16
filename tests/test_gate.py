import pytest

from evals.check_gate import check, parse_mins


def test_gate_passes_and_fails_per_metric():
    rows = check({"hit_rate": 0.92, "mrr": 0.70}, {"hit_rate": 0.9, "mrr": 0.75})
    assert [(k, ok) for k, _, _, ok in rows] == [("hit_rate", True), ("mrr", False)]


def test_missing_metric_counts_as_failure():
    assert check({"hit_rate": 0.9}, {"faithfulness": 0.8})[0][3] is False


def test_boundary_value_passes_and_parsing_errors_are_clear():
    assert check({"mrr": 0.75}, {"mrr": 0.75})[0][3] is True
    assert parse_mins(["hit_rate=0.88", "mrr=0.75"]) == {"hit_rate": 0.88, "mrr": 0.75}
    with pytest.raises(SystemExit):
        parse_mins(["hit_rate"])
