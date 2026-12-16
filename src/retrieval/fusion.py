"""Pure helper functions: reciprocal rank fusion and per-source diversity cap."""


def rrf(result_lists: list[list[dict]], k: int = 60) -> list[dict]:
    """Reciprocal Rank Fusion. Each hit needs an 'id'. Score = sum over lists of 1/(k + rank)."""
    fused: dict[str, dict] = {}
    for hits in result_lists:
        for rank, h in enumerate(hits, 1):
            entry = fused.setdefault(h["id"], {**h, "score": 0.0})
            entry["score"] += 1.0 / (k + rank)
            for key in ("dense_score", "bm25_score"):  # keep per-retriever scores for debugging
                if key in h:
                    entry[key] = h[key]
    return sorted(fused.values(), key=lambda h: -h["score"])


def cap_per_source(hits: list[dict], max_per_source: int | None) -> list[dict]:
    """Keep at most N chunks from the same file (order preserved). None = no cap."""
    if not max_per_source:
        return hits
    counts: dict[str, int] = {}
    out = []
    for h in hits:
        counts[h["source"]] = counts.get(h["source"], 0) + 1
        if counts[h["source"]] <= max_per_source:
            out.append(h)
    return out
