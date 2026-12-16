"""Pick a RELEVANCE_THRESHOLD from a retrieval-only results file (uses each question's top reranker score).

  python -m evals.calibrate_threshold --name agent_retrieval

The threshold is only valid for the reranker model that produced the scores. Re-run it if you change RERANK_MODEL.
"""
import argparse
import json
from statistics import median

from evals.run_eval import RESULTS


def rates(answerable: list[float], unanswerable: list[float], t: float) -> tuple[float, float]:
    """(share of answerable questions that would be refused, share of unanswerable ones correctly refused)"""
    fa = sum(s < t for s in answerable) / len(answerable)
    caught = sum(s < t for s in unanswerable) / len(unanswerable) if unanswerable else 0.0
    return fa, caught


def suggest_threshold(answerable: list[float], unanswerable: list[float], max_false_abstain: float = 0.05) -> float:
    """Highest threshold that still refuses at most `max_false_abstain` of answerable questions."""
    best = min(answerable)
    for t in sorted(set(answerable + unanswerable)):
        if rates(answerable, unanswerable, t)[0] <= max_false_abstain:
            best = t
    return round(best, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="agent_retrieval")
    ap.add_argument("--max-false-abstain", type=float, default=0.05)
    args = ap.parse_args()
    recs = json.loads((RESULTS / f"{args.name}.json").read_text(encoding="utf-8"))["records"]
    ans = [r["top_score"] for r in recs if r["type"] != "unanswerable" and r.get("top_score") is not None]
    una = [r["top_score"] for r in recs if r["type"] == "unanswerable" and r.get("top_score") is not None]
    print(f"answerable: n={len(ans)} min={min(ans):.2f} median={median(ans):.2f} max={max(ans):.2f}")
    print(f"unanswerable: n={len(una)} min={min(una):.2f} median={median(una):.2f} max={max(una):.2f}\n")
    print("| threshold | answerable wrongly refused | unanswerable correctly refused |")
    print("|---|---|---|")
    lo, hi = min(ans + una), max(ans + una)
    for i in range(11):
        t = lo + (hi - lo) * i / 10
        fa, caught = rates(ans, una, t)
        print(f"| {t:.2f} | {fa:.0%} | {caught:.0%} |")
    t = suggest_threshold(ans, una, args.max_false_abstain)
    fa, caught = rates(ans, una, t)
    print(f"\nSuggested RELEVANCE_THRESHOLD={t}  (wrongly refuses {fa:.0%} of answerable, catches {caught:.0%} of unanswerable)")
    print(f"Based on only {len(una)} unanswerable questions, so treat it as a rough guide.")


if __name__ == "__main__":
    main()
