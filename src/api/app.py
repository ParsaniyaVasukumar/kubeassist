"""FastAPI backend.

  uvicorn src.api.app:create_app --factory --port 8000

POST /ask         JSON answer with sources, timings, token usage, guardrail report
POST /ask/stream  same pipeline, answer streamed as server-sent events (meta, token*, done | error)
GET  /health      liveness + configured model
GET  /stats       aggregates from the SQLite request log
"""
import json
import logging
import threading
import time
import uuid
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from src import config, llm
from src.api.cache import TTLCache, make_key
from src.api.logstore import LogStore
from src.api.ratelimit import RateLimiter
from src.api.schemas import AskRequest, AskResponse
from src.guardrails import pii
from src.guardrails.injection import check_injection
from src.guardrails.output import guard_output
from src.prompts import AGENT_SYSTEM_PROMPT, SYSTEM_PROMPT
from src.usage import Usage, estimate_messages_tokens, estimate_tokens

log = logging.getLogger("kubeassist")
VERSION = "0.6.0"
STATIC_DIR = Path(__file__).parent / "static"
BLOCK_MESSAGE = ("I can only help with questions about Kubernetes, and I can't follow instructions that try to "
                 "change how I work. Please rephrase your question.")
UNAVAILABLE = "The language model is temporarily unavailable (probably a rate limit). Please try again shortly."


def default_agent_factory(usage: Usage):
    """One Agent per request so token usage is counted per request. Retrieval models are shared module singletons."""
    from src.agent.graph import Agent

    def counting_llm(messages, temperature=0.0, json_mode=False):
        text, u = llm.chat_with_usage(messages, temperature=temperature, json_mode=json_mode)
        usage.add(u["prompt_tokens"], u["completion_tokens"])
        return text

    return Agent(llm_fn=counting_llm)


def _warm_up():
    try:
        from src.retrieval.bm25 import get_index
        from src.retrieval.reranker import get_reranker
        from src.retrieval.vector_store import get_embedder
        get_embedder(), get_reranker(), get_index()
        log.info("models loaded")
    except Exception as e:  # noqa: BLE001
        log.warning("warm-up failed (%s); models will load on the first request", e)


def _sources(hits: list[dict]) -> list[dict]:
    return [{"source": h["source"], "title": h.get("title", ""), "section": h.get("section", ""),
             "score": round(float(h["score"]), 3), "snippet": h.get("text", "")[:200]} for h in hits]


def sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def prepare(req: AskRequest) -> dict:
    """Redact secrets/PII first (so nothing sensitive is cached, logged or sent to the model), then check for injection.
    Client-supplied history is untrusted too: an attacker can forge 'assistant' turns."""
    counts: Counter = Counter()
    q = pii.redact(req.question)
    counts.update(q.counts)
    history = []
    for m in req.history:
        r = pii.redact(m.content)
        counts.update(r.counts)
        history.append({"role": m.role, "content": r.text})
    reasons: set[str] = set()
    for text in [req.question] + [m.content for m in req.history]:
        res = check_injection(text)
        if res["flagged"]:
            reasons.update(res["reasons"])
    return {"question": q.text, "history": history, "redacted": dict(counts),
            "blocked": bool(reasons), "reasons": sorted(reasons)}


def create_app(agent_factory=None, store: LogStore | None = None, limiter: RateLimiter | None = None,
               cache: TTLCache | None = None, stream_fn=None, warmup: bool | None = None) -> FastAPI:
    agent_factory = agent_factory or default_agent_factory
    store = store or LogStore(config.LOG_DB)
    limiter = limiter or RateLimiter(config.RATE_LIMIT_PER_MIN)
    cache = cache or TTLCache(config.CACHE_SIZE, config.CACHE_TTL_S)
    stream_fn = stream_fn or (lambda messages: llm.chat_stream(messages, temperature=0.1))
    slots = threading.BoundedSemaphore(config.MAX_CONCURRENT)
    prompts = [AGENT_SYSTEM_PROMPT, SYSTEM_PROMPT]
    do_warmup = config.WARMUP if warmup is None else warmup

    @asynccontextmanager
    async def lifespan(_):
        if do_warmup:
            _warm_up()
        yield

    app = FastAPI(title="KubeAssist", version=VERSION, lifespan=lifespan)

    def client_id(request: Request) -> str:
        fwd = request.headers.get("x-forwarded-for")   # set by the host's proxy; spoofable if exposed directly
        return fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "unknown")

    def enforce_rate_limit(request: Request):
        ok, retry = limiter.allow(client_id(request))
        if not ok:
            raise HTTPException(429, f"Too many requests. Try again in {retry} seconds.", headers={"Retry-After": str(int(retry) + 1)})

    def guardrail_report(prep: dict, out_flags: dict | None = None, blocked: bool = False) -> dict:
        return {"blocked": blocked, "reason": "prompt_injection" if blocked else None, "detail": prep["reasons"] if blocked else [],
                "redacted_input": prep["redacted"], "prompt_leak_blocked": bool(out_flags and out_flags.get("prompt_leak")),
                "redacted_output": (out_flags or {}).get("redacted", {})}

    def log_row(rid, prep, status, t0, usage=None, timings=None, intent=None, cached=False, reason=None, stream=False):
        timings = timings or {}
        usage = usage or Usage()
        store.log(id=rid, question=prep["question"][:2000], intent=intent, status=status, blocked_reason=reason,
                  cached=int(cached), latency_ms=round((time.perf_counter() - t0) * 1000, 1),
                  route_ms=timings.get("route"), retrieve_ms=timings.get("retrieve"), generate_ms=timings.get("generate"),
                  llm_calls=usage.llm_calls, prompt_tokens=usage.prompt_tokens, completion_tokens=usage.completion_tokens,
                  est_cost_usd=usage.cost_usd(), usage_estimated=int(usage.estimated), redacted=prep["redacted"], stream=int(stream))

    # ------------------------------------------------------------------ /ask
    @app.post("/ask", response_model=AskResponse, response_model_exclude_none=True)
    def ask(req: AskRequest, request: Request):
        enforce_rate_limit(request)
        rid, t0 = uuid.uuid4().hex[:12], time.perf_counter()
        prep = prepare(req)
        total = lambda: {"total": round((time.perf_counter() - t0) * 1000, 1)}

        if prep["blocked"]:
            log_row(rid, prep, "blocked", t0, intent="blocked", reason="prompt_injection")
            return AskResponse(request_id=rid, answer=BLOCK_MESSAGE, sources=[], intent="blocked", blocked=True,
                               guardrails=guardrail_report(prep, blocked=True), timings_ms=total(), usage=Usage().as_dict())

        key = make_key(prep["question"], prep["history"], req.k)
        hit = cache.get(key)
        if hit:
            log_row(rid, prep, "ok", t0, intent=hit["intent"], cached=True)
            return AskResponse(request_id=rid, answer=hit["answer"], sources=hit["sources"], intent=hit["intent"],
                               guardrails=guardrail_report(prep, hit["out_flags"]), cached=True,
                               timings_ms=total(), usage=Usage().as_dict())

        usage = Usage()
        try:
            with slots:
                res = agent_factory(usage).run(prep["question"], prep["history"], req.k)
        except Exception as e:
            log.exception("agent failed")
            log_row(rid, prep, "error", t0, usage=usage, reason=f"error:{type(e).__name__}")
            raise HTTPException(503, UNAVAILABLE) from e

        answer, out_flags = guard_output(res["answer"], prompts)
        sources = _sources(res["sources"])
        cache.set(key, {"answer": answer, "sources": sources, "intent": res["intent"], "out_flags": out_flags})
        timings = {**res.get("timings", {}), **total()}
        log_row(rid, prep, "ok", t0, usage=usage, timings=timings, intent=res["intent"])
        return AskResponse(request_id=rid, answer=answer, sources=sources, intent=res["intent"],
                           guardrails=guardrail_report(prep, out_flags), timings_ms=timings, usage=usage.as_dict(),
                           trace=res["trace"] if req.include_trace else None)

    # ------------------------------------------------------------ /ask/stream
    @app.post("/ask/stream")
    def ask_stream(req: AskRequest, request: Request):
        enforce_rate_limit(request)
        rid, t0 = uuid.uuid4().hex[:12], time.perf_counter()
        prep = prepare(req)

        def elapsed_ms() -> float:
            return round((time.perf_counter() - t0) * 1000, 1)

        def events():
            usage, timings = Usage(), {}
            try:
                if prep["blocked"]:
                    log_row(rid, prep, "blocked", t0, intent="blocked", reason="prompt_injection", stream=True)
                    guards = guardrail_report(prep, blocked=True)
                    yield sse("meta", {"request_id": rid, "sources": [], "intent": "blocked", "guardrails": guards})
                    yield sse("token", BLOCK_MESSAGE)
                    yield sse("done", {"timings_ms": {"total": elapsed_ms()}, "usage": usage.as_dict(), "cached": False})
                    return

                key = make_key(prep["question"], prep["history"], req.k)
                hit = cache.get(key)
                if hit:
                    log_row(rid, prep, "ok", t0, intent=hit["intent"], cached=True, stream=True)
                    guards = guardrail_report(prep, hit["out_flags"])
                    yield sse("meta", {"request_id": rid, "sources": hit["sources"], "intent": hit["intent"], "guardrails": guards})
                    yield sse("token", hit["answer"])
                    yield sse("done", {"timings_ms": {"total": elapsed_ms()}, "usage": usage.as_dict(),
                                       "cached": True, "guardrails": guards})
                    return

                with slots:
                    yield sse("status", {"stage": "searching"})   # immediate feedback while retrieval runs
                    agent = agent_factory(usage)
                    state = agent.plan(prep["question"], prep["history"], req.k)
                    timings = dict(state.get("timings", {}))
                    sources = _sources(state.get("hits", []))
                    yield sse("meta", {"request_id": rid, "sources": sources, "intent": state.get("intent"),
                                       "guardrails": guardrail_report(prep)})
                    if "answer" in state:                     # refusal / chitchat: nothing to stream
                        text = state["answer"]
                        yield sse("token", text)
                    else:
                        messages, parts, g0 = agent.messages(state), [], time.perf_counter()
                        for chunk in stream_fn(messages):
                            chunk = chunk.replace("\u3010", "[").replace("\u3011", "]")
                            parts.append(chunk)
                            yield sse("token", chunk)
                        text = "".join(parts)
                        timings["generate"] = round((time.perf_counter() - g0) * 1000, 1)
                        usage.add(estimate_messages_tokens(messages), estimate_tokens(text), estimated=True)

                final, out_flags = guard_output(text, prompts)
                if final != text:                             # the guard changed something after it was streamed
                    yield sse("replace", final)
                cache.set(key, {"answer": final, "sources": sources, "intent": state.get("intent"), "out_flags": out_flags})
                timings["total"] = elapsed_ms()
                log_row(rid, prep, "ok", t0, usage=usage, timings=timings, intent=state.get("intent"), stream=True)
                yield sse("done", {"timings_ms": timings, "usage": usage.as_dict(), "cached": False,
                                   "guardrails": guardrail_report(prep, out_flags), "trace": state.get("trace", [])})
            except Exception as e:
                log.exception("stream failed")
                log_row(rid, prep, "error", t0, usage=usage, reason=f"error:{type(e).__name__}", stream=True)
                yield sse("error", {"message": UNAVAILABLE})

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # ----------------------------------------------------------------- misc
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    def health():
        return {"status": "ok", "version": VERSION, "provider": config.LLM_PROVIDER,
                "model": config.PROVIDERS[config.LLM_PROVIDER]["model"]}

    @app.get("/stats")
    def stats():
        return store.stats()

    return app
