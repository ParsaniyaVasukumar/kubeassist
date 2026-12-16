import numpy as np
import pytest

from src import config
from src.retrieval import vector_store as vs


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


CHUNKS = [
    {"id": "a", "text": "about pods", "source": "pods.md", "title": "Pods", "section": "S1"},
    {"id": "b", "text": "about taints", "source": "taint.md", "title": "Taints", "section": "S2"},
    {"id": "c", "text": "about jobs", "source": "job.md", "title": "Jobs", "section": "S3"},
]
EMB = np.stack([unit([1, 0, 0]), unit([0, 1, 0.1]), unit([0, 0, 1])])


def test_array_index_returns_nearest_chunks_in_order():
    idx = vs.ArrayIndex(EMB, CHUNKS)
    hits = idx.search(unit([0, 1, 0.5]), 2)
    assert [h["id"] for h in hits] == ["b", "c"] and hits[0]["score"] > hits[1]["score"]
    assert hits[0]["source"] == "taint.md" and hits[0]["text"] == "about taints"
    assert len(idx.search(unit([1, 0, 0]), 10)) == 3          # k larger than the index is fine


def test_array_index_rejects_misaligned_inputs():
    with pytest.raises(ValueError):
        vs.ArrayIndex(EMB[:2], CHUNKS)


def test_export_and_load_round_trip(tmp_path):
    metas = [{"source": c["source"], "title": c["title"], "section": c["section"]} for c in CHUNKS]
    n = vs.save_array_index([c["id"] for c in CHUNKS], [c["text"] for c in CHUNKS], metas, EMB, tmp_path)
    assert n == 3
    idx = vs.ArrayIndex.load(tmp_path)
    assert idx.chunks == CHUNKS and np.allclose(idx.emb, EMB)
    assert idx.search(unit([0, 0, 1]), 1)[0]["id"] == "c"


def test_search_dispatches_to_the_array_backend(monkeypatch, tmp_path):
    vs.save_array_index(["a", "b", "c"], [c["text"] for c in CHUNKS],
                        [{"source": c["source"], "title": c["title"], "section": c["section"]} for c in CHUNKS], EMB, tmp_path)
    class FakeEmbedder:
        def encode(self, text, normalize_embeddings=True):
            assert text.startswith(vs.QUERY_PREFIX)
            return unit([0, 0, 1])
    monkeypatch.setattr(config, "INDEX_BACKEND", "array")
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path)
    monkeypatch.setattr(vs, "get_embedder", lambda: FakeEmbedder())
    vs.get_array_index.cache_clear()
    try:
        assert vs.search("how do jobs work", 1)[0]["source"] == "job.md"
        assert len(vs.all_chunks()) == 3 and vs.index_size() == 3
    finally:
        vs.get_array_index.cache_clear()


def test_auto_backend_prefers_array_only_when_chroma_is_absent(monkeypatch, tmp_path):
    (tmp_path / "idx").mkdir()
    (tmp_path / "idx" / "embeddings.npy").write_bytes(b"x")
    monkeypatch.setattr(config, "INDEX_BACKEND", "auto")
    monkeypatch.setattr(config, "INDEX_DIR", tmp_path / "idx")
    monkeypatch.setattr(config, "CHROMA_DIR", tmp_path / "no-chroma")
    assert vs.active_backend() == "array"
    (tmp_path / "no-chroma").mkdir()
    assert vs.active_backend() == "chroma"                    # your machine keeps using Chroma
    monkeypatch.setattr(config, "INDEX_BACKEND", "array")
    assert vs.active_backend() == "array"
