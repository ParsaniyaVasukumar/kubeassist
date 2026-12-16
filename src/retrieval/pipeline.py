"""Configurable retrieval pipeline.

modes:  dense | bm25 | hybrid (dense + BM25 via RRF) | hybrid_rerank (hybrid + cross-encoder)
        | dense_rerank (dense only + cross-encoder; tests whether BM25 earns its place)
Optional max_per_source limits how many chunks of one file can appear in the final top-k.
"""
from src import config
from src.retrieval.fusion import cap_per_source, rrf

MODES = ("dense", "bm25", "hybrid", "hybrid_rerank", "dense_rerank")


def _default_dense(q, n):
    from src.retrieval.vector_store import search
    hits = search(q, n)
    return [{**h, "dense_score": h["score"]} for h in hits]


def _default_bm25(q, n):
    from src.retrieval.bm25 import bm25_search
    return bm25_search(q, n)


def _default_rerank(q, hits):
    from src.retrieval.reranker import rerank
    return rerank(q, hits)


def retrieve(query: str, k: int = config.TOP_K, mode: str = "hybrid_rerank",
             candidates: int = config.CANDIDATES, rerank_top: int = config.RERANK_TOP,
             max_per_source: int | None = None,
             extra_queries: list[str] | None = None, rerank_query: str | None = None,
             dense_fn=None, bm25_fn=None, rerank_fn=None) -> list[dict]:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    dense_fn, bm25_fn, rerank_fn = dense_fn or _default_dense, bm25_fn or _default_bm25, rerank_fn or _default_rerank

    # extra_queries (hybrid modes only): candidates from every query are fused before reranking.
    queries = [query] + [q for q in (extra_queries or []) if q and q != query]
    rq = rerank_query or query

    if mode == "dense":
        hits = dense_fn(query, candidates if max_per_source else k)
    elif mode == "bm25":
        hits = bm25_fn(query, candidates if max_per_source else k)
    elif mode == "dense_rerank":
        lists = [dense_fn(q, candidates) for q in queries]
        hits = lists[0] if len(lists) == 1 else rrf(lists)
        hits = rerank_fn(rq, hits[:rerank_top])
    else:
        hits = rrf([fn(q, candidates) for q in queries for fn in (dense_fn, bm25_fn)])
        if mode == "hybrid_rerank":
            hits = rerank_fn(rq, hits[:rerank_top])
    return cap_per_source(hits, max_per_source)[:k]
