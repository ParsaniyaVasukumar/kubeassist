"""Embedding + vector search with two interchangeable backends.

chroma : what `ingest` writes. Used on your machine.
array  : plain numpy file (`export-index`). Used in Docker/Spaces: no Chroma, no on-disk format to keep in sync,
         and brute-force search is exact and takes about a millisecond for ~16k chunks.
"""
from __future__ import annotations

import gzip
import json
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from src import config

if TYPE_CHECKING:
    from src.ingestion.chunker import Chunk

# bge models work better when queries (not documents) carry this instruction prefix.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=1)
def get_embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(config.EMBED_MODEL)


# ---------------------------------------------------------------- chroma
def get_collection(reset: bool = False):
    import chromadb

    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    if reset:
        try:
            client.delete_collection(config.COLLECTION)
        except Exception:
            pass
    return client.get_or_create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})


def index_chunks(chunks: list[Chunk], batch_size: int = 128) -> int:
    from tqdm import tqdm

    col = get_collection(reset=True)
    embedder = get_embedder()
    for i in tqdm(range(0, len(chunks), batch_size), desc="Embedding"):
        batch = chunks[i:i + batch_size]
        # Embed with title + section context so chunks are self-explanatory.
        texts = [f"{c.title} | {c.section}\n{c.text}" for c in batch]
        embs = embedder.encode(texts, normalize_embeddings=True).tolist()
        col.add(
            ids=[c.id for c in batch],
            embeddings=embs,
            documents=[c.text for c in batch],
            metadatas=[{"source": c.source, "title": c.title, "section": c.section} for c in batch],
        )
    return col.count()


# ----------------------------------------------------------------- array
class ArrayIndex:
    def __init__(self, embeddings: np.ndarray, chunks: list[dict]):
        if len(embeddings) != len(chunks):
            raise ValueError(f"{len(embeddings)} vectors but {len(chunks)} chunks")
        self.emb = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.chunks = chunks

    @classmethod
    def load(cls, directory: Path) -> ArrayIndex:
        emb = np.load(directory / "embeddings.npy")
        with gzip.open(directory / "chunks.jsonl.gz", "rt", encoding="utf-8") as f:
            chunks = [json.loads(line) for line in f]
        return cls(emb, chunks)

    def search(self, query_vec: np.ndarray, k: int) -> list[dict]:
        sims = self.emb @ np.asarray(query_vec, dtype=np.float32)   # vectors are normalised, so this is cosine similarity
        k = min(k, len(sims))
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return [{**self.chunks[i], "score": float(sims[i])} for i in top]


@lru_cache(maxsize=1)
def get_array_index() -> ArrayIndex:
    return ArrayIndex.load(config.INDEX_DIR)


def save_array_index(ids, docs, metas, embeddings, out_dir: Path) -> int:
    """Write the portable index. Inputs are parallel sequences (as returned by a Chroma `get`)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    emb = np.asarray(embeddings, dtype=np.float32)
    np.save(out_dir / "embeddings.npy", emb)
    with gzip.open(out_dir / "chunks.jsonl.gz", "wt", encoding="utf-8") as f:
        for cid, doc, meta in zip(ids, docs, metas):
            f.write(json.dumps({"id": cid, "text": doc, "source": meta["source"], "title": meta.get("title", ""),
                                "section": meta.get("section", "")}, ensure_ascii=False) + "\n")
    return len(emb)


def export_array_index(out_dir: Path | None = None, page: int = 5000) -> int:
    """Copy the Chroma collection into the portable array format."""
    col = get_collection()
    ids, docs, metas, embs, offset = [], [], [], [], 0
    while True:
        res = col.get(include=["documents", "metadatas", "embeddings"], limit=page, offset=offset)
        if not len(res["ids"]):
            break
        ids += list(res["ids"])
        docs += list(res["documents"])
        metas += list(res["metadatas"])
        embs += [np.asarray(e, dtype=np.float32) for e in res["embeddings"]]
        offset += page
    return save_array_index(ids, docs, metas, np.stack(embs), out_dir or config.INDEX_DIR)


# -------------------------------------------------------------- dispatch
def active_backend() -> str:
    if config.INDEX_BACKEND in ("chroma", "array"):
        return config.INDEX_BACKEND
    # auto: the portable index is used only when it is the only one present (i.e. inside the Docker image)
    if (config.INDEX_DIR / "embeddings.npy").exists() and not config.CHROMA_DIR.exists():
        return "array"
    return "chroma"


def search(query: str, k: int = config.TOP_K) -> list[dict]:
    q = get_embedder().encode(QUERY_PREFIX + query, normalize_embeddings=True)
    if active_backend() == "array":
        return get_array_index().search(q, k)
    col = get_collection()
    res = col.query(query_embeddings=[q.tolist()], n_results=k)
    hits = []
    for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append({"id": cid, "text": doc, "score": 1 - dist, **meta})
    return hits


def all_chunks() -> list[dict]:
    """Every chunk as {id, text, source, title, section} (used to build the BM25 index)."""
    if active_backend() == "array":
        return get_array_index().chunks
    col, chunks, offset, page = get_collection(), [], 0, 5000
    while True:
        res = col.get(include=["documents", "metadatas"], limit=page, offset=offset)
        if not res["ids"]:
            break
        for cid, doc, meta in zip(res["ids"], res["documents"], res["metadatas"]):
            chunks.append({"id": cid, "text": doc, **meta})
        offset += page
    return chunks


def index_size() -> int:
    return len(get_array_index().chunks) if active_backend() == "array" else get_collection().count()
