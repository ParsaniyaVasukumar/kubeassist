"""Baseline RAG: retrieve -> prompt -> answer with citations."""
from src import config, llm
from src.prompts import SYSTEM_PROMPT, build_context
from src.retrieval.vector_store import search


def answer(question: str, k: int = config.TOP_K, retrieve_fn=None) -> dict:
    hits = (retrieve_fn or search)(question, k)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{build_context(hits)}\n\nQuestion: {question}"},
    ]
    return {"question": question, "answer": llm.chat(messages), "sources": hits}
