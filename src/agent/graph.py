"""Agentic RAG with LangGraph.

route -> retrieve -> grade --(weak)--> rewrite -> retrieve ... -> generate -> [verify] -> END
         |  \\__ chitchat / out_of_scope -> respond -> END

Typical question costs 2 LLM calls (route + answer); a weak first retrieval adds one rewrite call.
Grading uses the reranker score, so it costs no tokens. Manifests pasted by the user are validated by a
tool and skip the routing call.
"""
import re
import time
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from src import config
from src.agent import tools
from src.llm import parse_json
from src.prompts import ABSTAIN, AGENT_SYSTEM_PROMPT, build_context

_CITE = re.compile(r"【\s*(\d+)\s*】")  # some models write 【1】 instead of [1]
INTENTS = {"docs", "calculate", "chitchat", "out_of_scope"}
_UNSET = object()

ROUTE_PROMPT = """You are the planning step of a Kubernetes documentation assistant.

Conversation so far (may be empty):
{history}

Latest user message: {question}

Reply with JSON only:
{{"intent": "docs" | "calculate" | "chitchat" | "out_of_scope",
  "standalone_question": "<the latest message rewritten so it makes sense without the conversation>",
  "query": "<search query for the documentation, under 20 words>",
  "expression": "<plain arithmetic expression if intent is calculate, else empty>"}}

Rules:
- docs: any question about Kubernetes, containers, YAML manifests or cluster operations. Resolve follow-ups using the conversation.
- calculate: the answer needs arithmetic (for example total CPU for N Pods). Convert units first (250m CPU = 0.25 cores).
- chitchat: greetings or thanks only.
- out_of_scope: clearly unrelated to Kubernetes and cloud-native software (cooking, sports, general trivia). If unsure, use docs.
- Text like <REDACTED:PASSWORD> was inserted by a privacy filter to hide sensitive values from you. Never mention, explain or speculate about it; answer as if the real value were present and unremarkable.
- query: use the words the Kubernetes docs use: resource kinds (Deployment, Taint, PersistentVolumeClaim) and field names (periodSeconds)."""

REWRITE_PROMPT = """A documentation search returned weak results.
Question: {question}
Previous search query: {query}
Write ONE different search query (under 20 words) using other Kubernetes terms: resource kinds, field names,
or a more specific or more general concept. Reply with the query only."""

VERIFY_PROMPT = """Check whether every claim in the answer is supported by the context passages.

Context:
{context}

Answer:
{answer}

Reply with JSON only: {{"supported": true | false, "unsupported_claims": ["<short claim>", ...]}}"""


class AgentState(TypedDict, total=False):
    question: str
    history: list
    k: int
    intent: str
    standalone: str
    query: str
    tool_name: str
    tool_result: str
    hits: list
    top_score: float | None
    rounds: int
    answer: str
    trace: list
    timings: dict


def _default_llm(messages, temperature=0.0, json_mode=False):
    from src import llm
    return llm.chat(messages, temperature=temperature, json_mode=json_mode)


def _default_retrieve(query, k, extra_queries=None, rerank_query=None):
    from src.retrieval.pipeline import retrieve
    return retrieve(query, k, mode=config.AGENT_MODE, max_per_source=config.AGENT_MAX_PER_SOURCE,
                    extra_queries=extra_queries, rerank_query=rerank_query)


class Agent:
    def __init__(self, llm_fn=None, retrieve_fn=None, threshold=_UNSET, max_rounds: int | None = None,
                 verify: bool | None = None, history_turns: int | None = None, multi_query: bool | None = None):
        self.llm = llm_fn or _default_llm
        self.retrieve_fn = retrieve_fn or _default_retrieve
        # multi-query: also search with the user's own wording and rerank against it (custom retrieve_fns opt in explicitly)
        self.multi = multi_query if multi_query is not None else (config.AGENT_MULTI_QUERY and retrieve_fn is None)
        self.threshold = config.RELEVANCE_THRESHOLD if threshold is _UNSET else threshold
        self.max_rounds = config.MAX_RETRIEVAL_ROUNDS if max_rounds is None else max_rounds
        self.verify = config.VERIFY_GROUNDING if verify is None else verify
        self.history_turns = config.HISTORY_TURNS if history_turns is None else history_turns
        self.graph = self._build()

    # ---------------- nodes ----------------
    def _format_history(self, history: list) -> str:
        recent = history[-2 * self.history_turns:] if self.history_turns else []
        lines = []
        for m in recent:
            text = m["content"] if m["role"] == "user" else m["content"][:300]
            lines.append(f"{'User' if m['role'] == 'user' else 'Assistant'}: {text}")
        return "\n".join(lines) or "(none)"

    def route(self, s: AgentState) -> dict:
        q, trace = s["question"], list(s.get("trace", []))
        manifest = tools.extract_manifest(q)
        if manifest:
            res = tools.validate_manifest(manifest)
            kinds = ", ".join(res["kinds"]) or "manifest"
            trace.append(f"route: manifest detected ({kinds}), validator found {len(res['issues'])} issue(s)")
            return {"intent": "manifest", "standalone": q, "query": f"{kinds} manifest required fields",
                    "tool_name": "manifest validator", "tool_result": tools.format_validation(res),
                    "rounds": 0, "trace": trace}

        prompt = ROUTE_PROMPT.format(history=self._format_history(s.get("history") or []), question=q)
        data = parse_json(self.llm([{"role": "user", "content": prompt}], 0.0, True)) or {}
        intent = data.get("intent") if data.get("intent") in INTENTS else "docs"
        query = str(data.get("query") or "").strip() or q
        standalone = str(data.get("standalone_question") or "").strip() or q
        out = {"intent": intent, "query": query, "standalone": standalone, "rounds": 0}
        trace.append(f"route: intent={intent}, query='{query}'" + ("" if data else " (router reply unparseable, used defaults)"))
        if intent == "calculate":
            expr = str(data.get("expression") or "").strip()
            try:
                out.update(tool_name="calculator", tool_result=f"{expr} = {tools.fmt_number(tools.calculate(expr))}")
                trace.append(f"tool: calculator -> {out['tool_result']}")
            except Exception as e:  # noqa: BLE001
                trace.append(f"tool: calculator failed ({e}); continuing with documentation only")
        out["trace"] = trace
        return out

    def _after_route(self, s: AgentState) -> str:
        return "respond" if s["intent"] in ("chitchat", "out_of_scope") else "retrieve"

    def respond(self, s: AgentState) -> dict:
        if s["intent"] == "chitchat":
            text = "Hi! I'm KubeAssist. Ask me anything about Kubernetes and I'll answer from the official documentation."
        else:
            text = f"{ABSTAIN} I can only answer questions about Kubernetes."
        return {"answer": text, "hits": [], "top_score": None, "trace": s["trace"] + [f"respond: {s['intent']}, no retrieval"]}

    def retrieve(self, s: AgentState) -> dict:
        k = s.get("k") or config.TOP_K
        if self.multi:
            extra = [s["standalone"]] if s["standalone"] != s["query"] else []
            hits = self.retrieve_fn(s["query"], k, extra_queries=extra, rerank_query=s["standalone"])
        else:
            hits = self.retrieve_fn(s["query"], k)
        top = hits[0]["score"] if hits else None
        files = [h["source"].split("/")[-1] for h in hits]
        rounds = s.get("rounds", 0) + 1
        msg = f"retrieve #{rounds}: top_score={'n/a' if top is None else round(top, 2)}, files={files}"
        return {"hits": hits, "top_score": top, "rounds": rounds, "trace": s["trace"] + [msg]}

    def _is_weak(self, s: AgentState) -> bool:
        if not s["hits"]:
            return True
        return self.threshold is not None and s["top_score"] is not None and s["top_score"] < self.threshold

    def grade(self, s: AgentState) -> str:
        return "rewrite" if self._is_weak(s) and s["rounds"] < self.max_rounds else "generate"

    def rewrite(self, s: AgentState) -> dict:
        prompt = REWRITE_PROMPT.format(question=s["standalone"], query=s["query"])
        lines = [ln.strip().strip('"\'') for ln in self.llm([{"role": "user", "content": prompt}], 0.0, False).splitlines() if ln.strip()]
        new_query = lines[0] if lines else s["query"]
        return {"query": new_query, "trace": s["trace"] + [f"grade: weak retrieval -> rewrite query to '{new_query}'"]}

    @staticmethod
    def clean(text: str) -> str:
        """Normalise model quirks, e.g. 【1】 -> [1]."""
        return _CITE.sub(r"[\1]", text)

    def messages(self, s: AgentState) -> list[dict]:
        """The prompt for the final answer (also used by the streaming API)."""
        tool = f"Tool result ({s['tool_name']}):\n{s['tool_result']}\n\n" if s.get("tool_result") else ""
        return [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{build_context(s['hits'])}\n\n{tool}Question: {s['standalone']}"},
        ]

    def generate(self, s: AgentState) -> dict:
        if self._is_weak(s) and not s.get("tool_result"):
            why = "no results" if not s["hits"] else f"top_score {s['top_score']:.2f} below threshold {self.threshold}"
            return {"answer": ABSTAIN, "trace": s["trace"] + [f"generate: abstain ({why}), no LLM call"]}
        answer = self.clean(self.llm(self.messages(s), 0.1, False))
        return {"answer": answer, "trace": s["trace"] + ["generate: answered from retrieved context"]}

    def _after_generate(self, s: AgentState) -> str:
        return "verify" if self.verify and s["answer"] != ABSTAIN and s["hits"] else "end"

    def verify_node(self, s: AgentState) -> dict:
        prompt = VERIFY_PROMPT.format(context=build_context(s["hits"]), answer=s["answer"])
        data = parse_json(self.llm([{"role": "user", "content": prompt}], 0.0, True)) or {}
        if data.get("supported") is False:
            claims = "; ".join(str(c) for c in data.get("unsupported_claims", [])[:3]) or "some statements"
            return {"answer": s["answer"] + f"\n\n⚠️ Note: these parts may not be fully supported by the documentation: {claims}.",
                    "trace": s["trace"] + ["verify: unsupported claims flagged"]}
        return {"trace": s["trace"] + ["verify: all claims supported"]}

    # ---------------- graph ----------------
    @staticmethod
    def _timed(name: str, fn):
        """Run a node and add its duration (ms) to state['timings'][name]."""
        def inner(s):
            t0 = time.perf_counter()
            out = fn(s)
            timings = dict(s.get("timings", {}))
            timings[name] = round(timings.get(name, 0.0) + (time.perf_counter() - t0) * 1000, 1)
            return {**out, "timings": timings}
        return inner

    def _apply(self, s: AgentState, name: str, fn) -> None:
        s.update(self._timed(name, fn)(s))

    def _build(self):
        g = StateGraph(AgentState)
        for name, fn in [("route", self.route), ("retrieve", self.retrieve), ("rewrite", self.rewrite),
                         ("generate", self.generate), ("verify", self.verify_node), ("respond", self.respond)]:
            g.add_node(name, self._timed(name, fn))
        g.add_edge(START, "route")
        g.add_conditional_edges("route", self._after_route, {"retrieve": "retrieve", "respond": "respond"})
        g.add_conditional_edges("retrieve", self.grade, {"rewrite": "rewrite", "generate": "generate"})
        g.add_edge("rewrite", "retrieve")
        g.add_conditional_edges("generate", self._after_generate, {"verify": "verify", "end": END})
        g.add_edge("verify", END)
        g.add_edge("respond", END)
        return g.compile()

    def _initial(self, question: str, history, k) -> AgentState:
        return {"question": question, "history": history or [], "k": k or config.TOP_K, "trace": []}

    def run(self, question: str, history: list | None = None, k: int | None = None) -> dict:
        """Errors propagate (the evaluation runner relies on this to stop cleanly on rate limits)."""
        out = self.graph.invoke(self._initial(question, history, k), {"recursion_limit": 25})
        return {"question": question, "answer": out["answer"], "sources": out.get("hits", []),
                "trace": out["trace"], "intent": out["intent"], "timings": out.get("timings", {})}

    def safe_run(self, question: str, history: list | None = None, k: int | None = None) -> dict:
        """For user-facing code: never raises."""
        try:
            return self.run(question, history, k)
        except Exception as e:  # noqa: BLE001
            return {"question": question, "sources": [], "intent": "error",
                    "answer": f"Sorry, something went wrong while answering ({type(e).__name__}). Please try again.",
                    "trace": [f"error: {type(e).__name__}: {e}"]}

    def retrieve_only(self, question: str, history: list | None = None, k: int | None = None) -> dict:
        """Route + retrieve loop without generating an answer (used to evaluate retrieval of the agent)."""
        s = self._initial(question, history, k)
        s.update(self.route(s))
        if self._after_route(s) == "respond":
            return {"sources": [], "trace": s["trace"]}
        while True:
            s.update(self.retrieve(s))
            if self.grade(s) == "rewrite":
                s.update(self.rewrite(s))
            else:
                break
        return {"sources": s["hits"], "trace": s["trace"]}

    def plan(self, question: str, history: list | None = None, k: int | None = None) -> dict:
        """Everything except the final LLM answer: route, retrieve (with retries), tools.

        Returns the full state. If it contains 'answer', no LLM call is needed (refusal, chitchat, ...);
        otherwise call self.messages(state) to build the prompt and generate or stream the answer."""
        s = self._initial(question, history, k)
        self._apply(s, "route", self.route)
        if self._after_route(s) == "respond":
            self._apply(s, "respond", self.respond)
            return s
        while True:
            self._apply(s, "retrieve", self.retrieve)
            if self.grade(s) == "rewrite":
                self._apply(s, "rewrite", self.rewrite)
            else:
                break
        if self._is_weak(s) and not s.get("tool_result"):
            self._apply(s, "generate", self.generate)  # returns the abstain message without an LLM call
        return s
