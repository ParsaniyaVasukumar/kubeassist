"""Registry of systems under evaluation. Each provides:
  retrieve(question, k) -> list[hit]      (used by --retrieval-only, no LLM calls)
  answer(question, k)   -> {"answer", "sources"}
Imports are lazy so tests and validation don't load the models.
"""


def _dense_retrieve(question: str, k: int) -> list[dict]:
    from src.retrieval.vector_store import search
    return search(question, k)


def _dense_answer(question: str, k: int) -> dict:
    from src.rag import answer
    return answer(question, k)


def _pipeline_system(mode: str, **opts) -> dict:
    def retrieve(question: str, k: int) -> list[dict]:
        from src.retrieval.pipeline import retrieve as r
        return r(question, k, mode=mode, **opts)

    def answer(question: str, k: int) -> dict:
        from src.rag import answer as a
        return a(question, k, retrieve_fn=lambda q, kk: retrieve(q, kk))

    return {"retrieve": retrieve, "answer": answer}


_AGENTS: dict = {}


def _get_agent(multi: bool):
    if multi not in _AGENTS:
        from src.agent.graph import Agent
        _AGENTS[multi] = Agent(multi_query=multi)
    return _AGENTS[multi]


def _agent_system(multi: bool) -> dict:
    def retrieve(question: str, k: int) -> list[dict]:
        """Costs one small LLM call (query rewriting) per question, unlike the other retrieval-only systems."""
        return _get_agent(multi).retrieve_only(question, k=k)["sources"]

    def answer(question: str, k: int) -> dict:
        return _get_agent(multi).run(question, k=k)

    return {"retrieve": retrieve, "answer": answer}


SYSTEMS = {
    "baseline": {"retrieve": _dense_retrieve, "answer": _dense_answer},
    "bm25": _pipeline_system("bm25"),
    "hybrid": _pipeline_system("hybrid"),
    "reranked": _pipeline_system("hybrid_rerank"),
    "agent": _agent_system(multi=False),        # rewritten query only (final choice; matches agent_retrieval.json)
    "agent_multi": _agent_system(multi=True),   # original + rewritten query, reranked against the original
    "reranked_cap2": _pipeline_system("hybrid_rerank", max_per_source=2),
    # ablations
    "dense_reranked_cap2": _pipeline_system("dense_rerank", max_per_source=2),     # no BM25
    "reranked_cap2_top15": _pipeline_system("hybrid_rerank", max_per_source=2, rerank_top=15),  # cheaper
}
