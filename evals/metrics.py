"""Evaluation metrics.

Free, deterministic (no LLM):  hit-rate@k, MRR, abstention detection.
LLM-judged (1 call per answer): faithfulness, correctness.
"""
import json
import re
from statistics import mean

from src import config, llm

ANSWERABLE_EXCLUDE = {"unanswerable"}


# ---------- retrieval ----------
def retrieval_metrics(retrieved_files: list[str], expected: list[str]) -> tuple[bool, float]:
    """hit: any expected file among retrieved chunks. rr: 1/rank of the first matching chunk."""
    for rank, f in enumerate(retrieved_files, 1):
        if f in expected:
            return True, 1.0 / rank
    return False, 0.0


# ---------- abstention ----------
def is_abstain(answer: str) -> bool:
    a = answer.lower().replace("\u2019", "'")
    return "i don't know" in a or "i do not know" in a


# ---------- LLM judge ----------
JUDGE_PROMPT = """You are a strict evaluator of a documentation assistant.

Question: {question}

Reference answer (ground truth): {reference}

Retrieved context passages:
{context}

Assistant answer:
{answer}

Score two things:
1. faithfulness: are ALL claims in the assistant answer supported by the context passages above?
   1 = all supported, 0.5 = some claims unsupported, 0 = mostly unsupported or contradicted.
2. correctness: does the answer contain the key facts of the reference answer without contradicting it?
   1 = yes, 0.5 = partially, 0 = wrong or missing.

Write the reason in English. Reply with JSON only, no other text:
{{"faithfulness": <0|0.5|1>, "correctness": <0|0.5|1>, "reason": "<one short sentence>"}}"""


def parse_json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def _score(v) -> float | None:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if v in (0.0, 0.5, 1.0) else None


def judge(question: str, reference: str, hits: list[dict], answer: str) -> dict:
    context = "\n\n".join(f"[{i}] {h['text']}" for i, h in enumerate(hits, 1))
    prompt = JUDGE_PROMPT.format(question=question, reference=reference, context=context, answer=answer)
    for _ in range(2):  # one retry if the judge returns malformed JSON
        raw = llm.chat([{"role": "user", "content": prompt}], temperature=0.0,
                       provider=config.JUDGE_PROVIDER, json_mode=True)
        data = parse_json(raw)
        if data:
            f, c = _score(data.get("faithfulness")), _score(data.get("correctness"))
            if f is not None and c is not None:
                return {"faithfulness": f, "correctness": c, "judge_reason": str(data.get("reason", ""))}
    return {"faithfulness": None, "correctness": None, "judge_reason": "judge_failed"}


# ---------- aggregation ----------
def _avg(values):
    vals = [v for v in values if v is not None]
    return round(mean(vals), 3) if vals else None


def summarize_group(records: list[dict]) -> dict:
    ans = [r for r in records if r["type"] not in ANSWERABLE_EXCLUDE]
    unans = [r for r in records if r["type"] in ANSWERABLE_EXCLUDE]
    out = {"n": len(records)}
    if ans:
        out["hit_rate"] = _avg([float(r["hit"]) for r in ans])
        out["mrr"] = _avg([r["rr"] for r in ans])
        out["correctness"] = _avg([r.get("correctness") for r in ans])
        out["faithfulness"] = _avg([r.get("faithfulness") for r in ans])
        out["false_abstain"] = _avg([float(r["abstained"]) for r in ans if "abstained" in r])
    if unans:
        out["abstain_acc"] = _avg([float(r["abstained"]) for r in unans if "abstained" in r])
    out["latency_s"] = _avg([r.get("latency_s") for r in records])
    return out


def summarize(records: list[dict]) -> dict:
    summary = {"all": summarize_group(records)}
    for t in sorted({r["type"] for r in records}):
        summary[t] = summarize_group([r for r in records if r["type"] == t])
    return summary
