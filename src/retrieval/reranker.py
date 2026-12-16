"""Cross-encoder reranker: scores (query, chunk) pairs jointly, slower but more accurate than embeddings."""
import math
from functools import lru_cache

from src import config


@lru_cache(maxsize=1)
def get_reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(config.RERANK_MODEL, max_length=512)


def to_logits(scores: list[float]) -> list[float]:
    """sentence-transformers applies a sigmoid to single-label cross-encoders, which squashes every good match
    towards 1.0. Undo it so scores keep their resolution (ranking is unchanged). Raw logits pass through."""
    if not all(0.0 <= s <= 1.0 for s in scores):
        return scores
    out = []
    for s in scores:
        p = min(max(s, 1e-6), 1 - 1e-6)
        out.append(math.log(p / (1 - p)))
    return out


def rerank(query: str, hits: list[dict]) -> list[dict]:
    if not hits:
        return []
    pairs = [(query, f"{h['title']} | {h['section']}\n{h['text']}") for h in hits]
    scores = to_logits([float(s) for s in get_reranker().predict(pairs, batch_size=16)])
    ranked = sorted(zip(hits, scores), key=lambda x: -x[1])
    return [{**h, "score": float(s)} for h, s in ranked]
