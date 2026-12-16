"""BM25 keyword search over the same chunks that are stored in the vector DB."""
import re
from functools import lru_cache

_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_TOKEN = re.compile(r"[A-Za-z0-9]+")
STOP = {"a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in", "on", "for", "and", "or",
        "do", "does", "how", "what", "which", "i", "my", "me", "can", "it", "that", "this", "with", "as", "by"}


def tokenize(text: str) -> list[str]:
    """Lowercase tokens; camelCase identifiers are kept whole AND split (periodSeconds -> period, seconds)."""
    out: list[str] = []
    for tok in _TOKEN.findall(text):
        parts = _CAMEL.split(tok)
        if len(parts) > 1:
            out.extend(p.lower() for p in parts)
        out.append(tok.lower())
    return [t for t in out if t not in STOP]


def chunk_text_for_index(c: dict) -> str:
    """Same text the embedder saw: title | section + body."""
    return f"{c['title']} | {c['section']}\n{c['text']}"


class BM25Index:
    def __init__(self, chunks: list[dict]):
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(chunk_text_for_index(c)) for c in chunks])

    def search(self, query: str, k: int) -> list[dict]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        top = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [{**self.chunks[i], "score": float(scores[i]), "bm25_score": float(scores[i])}
                for i in top if scores[i] > 0]


@lru_cache(maxsize=1)
def get_index() -> BM25Index:
    """Build the BM25 index from the chunks already stored in the vector index (no re-embedding needed)."""
    from src.retrieval.vector_store import all_chunks

    return BM25Index(all_chunks())


def bm25_search(query: str, k: int) -> list[dict]:
    return get_index().search(query, k)
