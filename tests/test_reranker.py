import pytest

from src.retrieval import reranker


def test_to_logits_undoes_sigmoid_and_keeps_order():
    out = reranker.to_logits([0.5, 0.9, 0.999, 1.0])
    assert out[0] == pytest.approx(0.0)
    assert out == sorted(out) and out[3] < 14  # clipped, finite
    assert out[2] > out[1] > out[0]


def test_to_logits_leaves_raw_logits_alone():
    assert reranker.to_logits([-3.2, 0.4, 7.5]) == [-3.2, 0.4, 7.5]


def test_rerank_sorts_and_rescales(monkeypatch):
    class FakeModel:
        def predict(self, pairs, batch_size=16):
            return [0.2, 0.99, 0.6]
    monkeypatch.setattr(reranker, "get_reranker", lambda: FakeModel())
    hits = [{"id": str(i), "title": "t", "section": "s", "text": "x", "source": "a.md", "score": 0.0} for i in range(3)]
    out = reranker.rerank("q", hits)
    assert [h["id"] for h in out] == ["1", "2", "0"] and out[0]["score"] > 4
