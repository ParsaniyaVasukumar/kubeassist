"""Show which questions changed between two results files.

  python -m evals.diff_results reranked_cap2_retrieval agent_retrieval
  python -m evals.diff_results baseline_v2 agent_hard        # only questions present in both are compared
"""
import json
import sys

from evals.run_eval import RESULTS

SCORED = ("hit", "correctness", "faithfulness")


def _num(v):
    return None if v is None else float(v)


def diff(a_recs: list[dict], b_recs: list[dict]) -> dict:
    a, b = {r["id"]: r for r in a_recs}, {r["id"]: r for r in b_recs}
    rows, tally = [], {m: {"better": 0, "worse": 0, "same": 0} for m in SCORED}
    for qid in sorted(set(a) & set(b)):
        changes = {}
        for m in SCORED:
            va, vb = _num(a[qid].get(m)), _num(b[qid].get(m))
            if va is None or vb is None:
                continue
            key = "better" if vb > va else "worse" if vb < va else "same"
            tally[m][key] += 1
            if key != "same":
                changes[m] = (va, vb, key)
        if a[qid].get("abstained") != b[qid].get("abstained") and "abstained" in a[qid] and "abstained" in b[qid]:
            changes["abstained"] = (a[qid]["abstained"], b[qid]["abstained"], "changed")
        if changes:
            rows.append({"id": qid, "type": b[qid]["type"], "question": b[qid]["question"], "changes": changes})
    return {"common": len(set(a) & set(b)), "rows": rows, "tally": tally}


def main(name_a: str, name_b: str):
    load = lambda n: json.loads((RESULTS / f"{n}.json").read_text(encoding="utf-8"))["records"]
    res = diff(load(name_a), load(name_b))
    print(f"{name_a}  ->  {name_b}   ({res['common']} questions in both)\n")
    for r in res["rows"]:
        print(f"{r['id']} [{r['type']}] {r['question'][:90]}")
        for m, (va, vb, key) in r["changes"].items():
            print(f"    {m}: {va} -> {vb}  ({key})")
    print("\nSummary (questions where both files have a score):")
    for m, t in res["tally"].items():
        if sum(t.values()):
            print(f"  {m:12s} better={t['better']}  worse={t['worse']}  same={t['same']}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python -m evals.diff_results <results_a> <results_b>")
    main(sys.argv[1], sys.argv[2])
