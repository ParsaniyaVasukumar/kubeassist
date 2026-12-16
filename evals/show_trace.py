"""Print the saved agent trace (route, retrieval scores, decisions) for questions in a results file.

  python -m evals.show_trace agent_e2e q019 q059 q071
"""
import json
import sys

from evals.run_eval import RESULTS


def main(name: str, ids: list[str]):
    recs = {r["id"]: r for r in json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))["records"]}
    for qid in ids:
        r = recs.get(qid)
        if not r:
            print(f"{qid}: not in {name}\n")
            continue
        print(f"{qid} [{r['type']}] {r['question']}")
        scores = {k: r.get(k) for k in ("hit", "correctness", "faithfulness", "abstained")}
        print("  " + "  ".join(f"{k}={v}" for k, v in scores.items()))
        if r.get("judge_reason"):
            print(f"  judge: {r['judge_reason']}")
        print(f"  answer: {r.get('answer', '')[:400].replace(chr(10), ' ')}")
        for t in r.get("trace", ["(no trace saved)"]):
            print(f"    - {t}")
        print()


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit("usage: python -m evals.show_trace <results_name> <id> [<id> ...]")
    main(sys.argv[1], sys.argv[2:])
