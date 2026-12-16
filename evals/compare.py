"""Compare result files side by side (the ablation table for your README).

  python -m evals.compare baseline hybrid reranked agent
"""
import json
import sys
from pathlib import Path

RESULTS = Path(__file__).parent / "results"
COLS = ["hit_rate", "mrr", "correctness", "faithfulness", "false_abstain", "abstain_acc", "latency_s"]


def main(names: list[str]):
    print("| system | " + " | ".join(COLS) + " |")
    print("|---|" + "---|" * len(COLS))
    for n in names:
        s = json.loads((RESULTS / f"{n}.json").read_text(encoding="utf-8"))["summary"]["all"]
        print(f"| {n} | " + " | ".join("-" if s.get(c) is None else str(s[c]) for c in COLS) + " |")


if __name__ == "__main__":
    main(sys.argv[1:] or ["baseline"])
