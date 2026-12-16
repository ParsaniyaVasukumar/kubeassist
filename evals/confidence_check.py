"""Do retrieval misses have low reranker scores? (decides whether confidence-gated rewriting can work)

  python -m evals.confidence_check agent_multi_retrieval 2.67
"""
import json
import sys
from statistics import median

from evals.run_eval import RESULTS


def analyse(records: list[dict], threshold: float) -> dict:
    ans = [r for r in records if r["type"] != "unanswerable" and r.get("top_score") is not None]
    hits = [r for r in ans if r["hit"]]
    miss = [r for r in ans if not r["hit"]]
    return {
        "hits": hits, "miss": miss,
        "hits_below": [r for r in hits if r["top_score"] < threshold],
        "miss_below": [r for r in miss if r["top_score"] < threshold],
    }


def main(name: str, threshold: float):
    recs = json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))["records"]
    a = analyse(recs, threshold)
    for label in ("hits", "miss"):
        scores = [r["top_score"] for r in a[label]]
        print(f"{label:5s}: n={len(scores):2d}  median top_score={median(scores):.2f}  min={min(scores):.2f}  max={max(scores):.2f}")
    print(f"\nWith threshold {threshold}:")
    print(f"  misses below it : {len(a['miss_below'])} of {len(a['miss'])}   (these would get a rewrite retry)")
    print(f"  hits below it   : {len(a['hits_below'])} of {len(a['hits'])}   (these would be rewritten unnecessarily)")
    print("\nMissed questions:")
    for r in sorted(a["miss"], key=lambda r: r["top_score"]):
        print(f"  {r['id']} top_score={r['top_score']:6.2f}  {r['question'][:80]}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "agent_multi_retrieval", float(sys.argv[2]) if len(sys.argv) > 2 else 2.67)
