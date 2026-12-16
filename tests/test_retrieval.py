from src.retrieval.bm25 import BM25Index, tokenize
from src.retrieval.fusion import cap_per_source, rrf
from src.retrieval.pipeline import retrieve


def H(id_, source="a.md", score=0.0, **kw):
    return {"id": id_, "text": id_, "source": source, "title": "T", "section": "S", "score": score, **kw}


def test_tokenize_splits_camel_case_and_drops_stopwords():
    toks = tokenize("What is the periodSeconds default?")
    assert "periodseconds" in toks and "period" in toks and "seconds" in toks
    assert "the" not in toks and "what" not in toks


def test_bm25_finds_exact_number_phrase():
    chunks = [
        {"id": "1", "text": "Label values must be 63 characters or less.", "source": "labels.md", "title": "Labels", "section": ""},
        {"id": "2", "text": "Declarative validation of API fields and tags.", "source": "api.md", "title": "API", "section": ""},
        {"id": "3", "text": "Pods are the smallest deployable units.", "source": "pods.md", "title": "Pods", "section": ""},
    ]
    res = BM25Index(chunks).search("maximum length of a label value 63 characters", 3)
    assert res[0]["id"] == "1"


def test_rrf_rewards_agreement_between_retrievers():
    dense = [H("a"), H("b"), H("c")]
    keyword = [H("c"), H("d"), H("a")]
    fused = rrf([dense, keyword])
    ids = [h["id"] for h in fused]
    assert ids[0] == "a" and set(ids) == {"a", "b", "c", "d"}
    assert len(ids) == len(set(ids))  # no duplicates


def test_cap_per_source_limits_chunks_per_file():
    hits = [H("1", "x.md"), H("2", "x.md"), H("3", "x.md"), H("4", "y.md")]
    assert [h["id"] for h in cap_per_source(hits, 2)] == ["1", "2", "4"]
    assert cap_per_source(hits, None) == hits


def test_pipeline_modes_with_fakes():
    dense = lambda q, n: [H("d1", dense_score=0.9), H("shared", dense_score=0.8)][:n]
    bm = lambda q, n: [H("shared"), H("b1")][:n]
    rr = lambda q, hits: sorted(hits, key=lambda h: h["id"] != "b1")  # pretend b1 is the best match
    kw = dict(dense_fn=dense, bm25_fn=bm, rerank_fn=rr)
    assert [h["id"] for h in retrieve("q", 2, mode="dense", **kw)] == ["d1", "shared"]
    assert retrieve("q", 3, mode="hybrid", **kw)[0]["id"] == "shared"
    assert retrieve("q", 1, mode="hybrid_rerank", **kw)[0]["id"] == "b1"


def test_pipeline_cap_applies_after_rerank():
    dense = lambda q, n: [H(f"x{i}", "same.md") for i in range(5)] + [H("y1", "other.md")]
    bm = lambda q, n: []
    out = retrieve("q", 3, mode="hybrid_rerank", max_per_source=2, dense_fn=dense, bm25_fn=bm,
                   rerank_fn=lambda q, h: h)
    assert [h["source"] for h in out] == ["same.md", "same.md", "other.md"]


def test_dense_rerank_mode_ignores_bm25():
    dense = lambda q, n: [H("d1"), H("d2"), H("d3")][:n]
    def boom(q, n):
        raise AssertionError("bm25 must not be called")
    out = retrieve("q", 1, mode="dense_rerank", dense_fn=dense, bm25_fn=boom,
                   rerank_fn=lambda q, h: sorted(h, key=lambda x: x["id"] != "d3"))
    assert out[0]["id"] == "d3"


def test_multi_query_fuses_all_queries_and_reranks_with_the_original():
    seen = {"dense": [], "bm25": [], "rerank": []}
    def dense(q, n):
        seen["dense"].append(q)
        return [H(f"d-{q}")]
    def bm(q, n):
        seen["bm25"].append(q)
        return [H(f"b-{q}")]
    def rr(q, hits):
        seen["rerank"].append((q, sorted(h["id"] for h in hits)))
        return hits
    out = retrieve("rewritten", 5, mode="hybrid_rerank", extra_queries=["original", "rewritten"],
                   rerank_query="original", dense_fn=dense, bm25_fn=bm, rerank_fn=rr)
    assert seen["dense"] == ["rewritten", "original"] and seen["bm25"] == ["rewritten", "original"]
    assert seen["rerank"] == [("original", ["b-original", "b-rewritten", "d-original", "d-rewritten"])]
    assert len(out) == 4
