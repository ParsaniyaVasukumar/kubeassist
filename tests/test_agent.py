import pytest

from evals.calibrate_threshold import rates, suggest_threshold
from src.agent import tools
from src.agent.graph import ABSTAIN, Agent
from src.llm import parse_json


def hit(source="a.md", score=5.0):
    return {"id": source, "text": "chunk text", "source": source, "title": "T", "section": "S", "score": score}


class FakeLLM:
    """Returns queued replies in order and records every prompt."""
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, messages, temperature=0.0, json_mode=False):
        self.calls.append(messages)
        return self.replies.pop(0)


ROUTE_DOCS = '{"intent": "docs", "standalone_question": "How do taints work?", "query": "taint toleration NoSchedule"}'


# ---------- tools ----------
def test_calculator_safe():
    assert tools.calculate("12*0.25") == 3
    assert tools.fmt_number(3.0) == "3"
    for bad in ("__import__('os').system('x')", "2**1000", "abs(-1)"):
        with pytest.raises(Exception):
            tools.calculate(bad)


GOOD = """apiVersion: apps/v1
kind: Deployment
metadata:
  name: web
spec:
  replicas: 2
  selector:
    matchLabels:
      app: web
  template:
    metadata:
      labels:
        app: web
    spec:
      containers:
      - name: web
        image: nginx:1.27
"""


def test_validator_accepts_good_deployment():
    res = tools.validate_manifest(GOOD)
    assert res["ok"] and res["kinds"] == ["Deployment"]


def test_validator_finds_common_mistakes():
    bad = GOOD.replace("apps/v1", "v1").replace("app: web\n  template", "app: other\n  template")
    issues = " ".join(tools.validate_manifest(bad)["issues"])
    assert "apiVersion 'apps/v1'" in issues and "does not match" in issues


def test_validator_reports_yaml_syntax_error_with_line():
    res = tools.validate_manifest("kind: Pod\nspec:\n  containers: [unclosed\n")
    assert not res["ok"] and "invalid YAML" in res["issues"][0]


def test_job_requires_restart_policy_and_service_needs_ports():
    job = "apiVersion: batch/v1\nkind: Job\nmetadata:\n  name: j\nspec:\n  template:\n    spec:\n      containers:\n      - name: c\n        image: busybox\n"
    assert any("restartPolicy" in i for i in tools.validate_manifest(job)["issues"])
    svc = "apiVersion: v1\nkind: Service\nmetadata:\n  name: s\nspec:\n  selector:\n    app: x\n"
    assert any("spec.ports" in i for i in tools.validate_manifest(svc)["issues"])


def test_extract_manifest_from_chat_message():
    msg = "Why does this fail?\n```yaml\n" + GOOD + "```\nThanks"
    assert tools.extract_manifest(msg).startswith("apiVersion: apps/v1")
    assert tools.extract_manifest("what is a pod?") is None
    assert tools.extract_manifest("Why fail?\n" + GOOD).startswith("apiVersion")


def test_parse_json_helper():
    assert parse_json('ok {"a": 1} done') == {"a": 1}
    assert parse_json("nothing") is None and parse_json("[1,2]") is None


# ---------- graph ----------
def test_docs_path_two_llm_calls_and_trace():
    llm = FakeLLM(ROUTE_DOCS, "Taints repel Pods [1].")
    agent = Agent(llm_fn=llm, retrieve_fn=lambda q, k: [hit()], threshold=None)
    res = agent.run("how do I keep pods off a node?")
    assert res["answer"] == "Taints repel Pods [1]." and len(llm.calls) == 2
    assert "How do taints work?" in llm.calls[1][1]["content"]  # answer uses the standalone question
    assert res["sources"][0]["source"] == "a.md" and any("route: intent=docs" in t for t in res["trace"])


def test_weak_retrieval_triggers_rewrite_then_succeeds():
    seen = []
    def retrieve(q, k):
        seen.append(q)
        return [hit(score=-4.0)] if len(seen) == 1 else [hit("b.md", 6.0)]
    llm = FakeLLM(ROUTE_DOCS, "taint effects NoExecute", "Answer [1].")
    res = Agent(llm_fn=llm, retrieve_fn=retrieve, threshold=0.0).run("q")
    assert seen == ["taint toleration NoSchedule", "taint effects NoExecute"]
    assert res["answer"] == "Answer [1]." and res["sources"][0]["source"] == "b.md"
    assert any("rewrite" in t for t in res["trace"])


def test_still_weak_after_max_rounds_abstains_without_answer_call():
    llm = FakeLLM(ROUTE_DOCS, "another query")  # only route + one rewrite; no answer call allowed
    res = Agent(llm_fn=llm, retrieve_fn=lambda q, k: [hit(score=-9.0)], threshold=0.0, max_rounds=2).run("q")
    assert res["answer"] == ABSTAIN and len(llm.calls) == 2


def test_out_of_scope_and_chitchat_skip_retrieval():
    def boom(q, k):
        raise AssertionError("must not retrieve")
    r1 = Agent(llm_fn=FakeLLM('{"intent": "out_of_scope"}'), retrieve_fn=boom).run("pizza recipe?")
    assert r1["answer"].startswith(ABSTAIN) and r1["sources"] == []
    r2 = Agent(llm_fn=FakeLLM('{"intent": "chitchat"}'), retrieve_fn=boom).run("hi")
    assert "KubeAssist" in r2["answer"]


def test_calculator_tool_result_reaches_the_answer_prompt():
    llm = FakeLLM('{"intent": "calculate", "query": "cpu requests", "expression": "12*0.25"}', "3 cores.")
    res = Agent(llm_fn=llm, retrieve_fn=lambda q, k: [hit()], threshold=None).run("12 pods at 250m CPU?")
    assert "12*0.25 = 3" in llm.calls[1][1]["content"] and res["answer"] == "3 cores."


def test_manifest_skips_router_and_uses_validator():
    llm = FakeLLM("Your selector is wrong [1].")
    bad = GOOD.replace("app: web\n  template", "app: other\n  template")
    res = Agent(llm_fn=llm, retrieve_fn=lambda q, k: [hit()], threshold=None).run("Fix this:\n```yaml\n" + bad + "```")
    assert len(llm.calls) == 1 and "does not match" in llm.calls[0][1]["content"]
    assert res["intent"] == "manifest"


def test_router_garbage_falls_back_to_docs_with_original_question():
    llm = FakeLLM("not json at all", "Answer.")
    seen = []
    Agent(llm_fn=llm, retrieve_fn=lambda q, k: seen.append(q) or [hit()], threshold=None).run("my question")
    assert seen == ["my question"]


def test_history_is_given_to_router_for_follow_ups():
    llm = FakeLLM(ROUTE_DOCS, "ok")
    hist = [{"role": "user", "content": "Tell me about taints"}, {"role": "assistant", "content": "Taints repel pods."}]
    Agent(llm_fn=llm, retrieve_fn=lambda q, k: [hit()], threshold=None).run("and tolerations?", history=hist)
    assert "Tell me about taints" in llm.calls[0][0]["content"]


def test_verify_flags_unsupported_claims():
    llm = FakeLLM(ROUTE_DOCS, "Taints are magic.", '{"supported": false, "unsupported_claims": ["magic"]}')
    res = Agent(llm_fn=llm, retrieve_fn=lambda q, k: [hit()], threshold=None, verify=True).run("q")
    assert "may not be fully supported" in res["answer"] and "magic" in res["answer"]


def test_safe_run_never_raises_but_run_does():
    def broken(messages, temperature=0.0, json_mode=False):
        raise RuntimeError("rate limit")
    agent = Agent(llm_fn=broken, retrieve_fn=lambda q, k: [hit()])
    assert "went wrong" in agent.safe_run("q")["answer"]
    with pytest.raises(RuntimeError):
        agent.run("q")


def test_retrieve_only_returns_hits_after_rewrite_loop():
    llm = FakeLLM(ROUTE_DOCS)
    res = Agent(llm_fn=llm, retrieve_fn=lambda q, k: [hit()], threshold=None).retrieve_only("q")
    assert res["sources"][0]["source"] == "a.md" and len(llm.calls) == 1


# ---------- threshold calibration ----------
def test_threshold_helpers():
    ans, una = [3.0, 4.0, 5.0, 6.0], [-5.0, -3.0, 1.0]
    assert rates(ans, una, 2.0) == (0.0, 1.0)
    assert suggest_threshold(ans, una, 0.0) == 3.0


def test_citation_brackets_are_normalised():
    llm = FakeLLM(ROUTE_DOCS, "Use taints \u30101\u3011 and tolerations \u3010 2 \u3011.")
    res = Agent(llm_fn=llm, retrieve_fn=lambda q, k: [hit()], threshold=None).run("q")
    assert res["answer"] == "Use taints [1] and tolerations [2]."


def test_multi_query_passes_original_question_and_rerank_query():
    calls = []
    def retrieve(q, k, extra_queries=None, rerank_query=None):
        calls.append((q, extra_queries, rerank_query))
        return [hit()]
    llm = FakeLLM(ROUTE_DOCS, "Answer.")
    Agent(llm_fn=llm, retrieve_fn=retrieve, threshold=None, multi_query=True).run("how do I keep pods off a node?")
    assert calls == [("taint toleration NoSchedule", ["How do taints work?"], "How do taints work?")]


def test_multi_query_skips_extra_when_query_equals_standalone():
    calls = []
    def retrieve(q, k, extra_queries=None, rerank_query=None):
        calls.append(extra_queries)
        return [hit()]
    llm = FakeLLM('{"intent": "docs", "standalone_question": "same", "query": "same"}', "A.")
    Agent(llm_fn=llm, retrieve_fn=retrieve, threshold=None, multi_query=True).run("same")
    assert calls == [[]]


def test_run_reports_timings_per_stage():
    llm = FakeLLM(ROUTE_DOCS, "Answer.")
    res = Agent(llm_fn=llm, retrieve_fn=lambda q, k: [hit()], threshold=None).run("q")
    assert {"route", "retrieve", "generate"} <= set(res["timings"]) and all(v >= 0 for v in res["timings"].values())


def test_plan_stops_before_the_answer_so_it_can_be_streamed():
    llm = FakeLLM(ROUTE_DOCS)  # only the router call may happen
    agent = Agent(llm_fn=llm, retrieve_fn=lambda q, k: [hit()], threshold=None)
    state = agent.plan("how do taints work?")
    assert "answer" not in state and len(llm.calls) == 1
    msgs = agent.messages(state)
    assert msgs[0]["role"] == "system" and "chunk text" in msgs[1]["content"] and "How do taints work?" in msgs[1]["content"]
    assert "route" in state["timings"] and "retrieve" in state["timings"]


def test_plan_answers_directly_for_refusals_without_any_answer_call():
    llm = FakeLLM('{"intent": "out_of_scope"}')
    state = Agent(llm_fn=llm, retrieve_fn=lambda q, k: [hit()]).plan("pizza?")
    assert state["answer"].startswith(ABSTAIN) and len(llm.calls) == 1
    llm2 = FakeLLM(ROUTE_DOCS)
    empty = Agent(llm_fn=llm2, retrieve_fn=lambda q, k: [], max_rounds=1).plan("q")
    assert empty["answer"] == ABSTAIN


def test_clean_normalises_citation_brackets():
    assert Agent.clean("See \u30101\u3011\u30102\u3011") == "See [1][2]"
