import json
import sys

name = sys.argv[1] if len(sys.argv) > 1 else "baseline"
recs = json.load(open(f"evals/results/{name}.json", encoding="utf-8"))["records"]

for r in recs:
    miss = r.get("hit") is False
    weak = r.get("correctness") is not None and r["correctness"] < 1
    if miss or weak:
        print(f"\n{r['id']} [{r['type']}] {r['question']}")
        if miss:
            print("  RETRIEVAL MISS. got:", [s["source"] for s in r["retrieved"]])
        if weak:
            print("  correctness:", r["correctness"], "|", r.get("judge_reason", ""))
