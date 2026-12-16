"""Fail (exit code 1) if a results file is below the given minimums. Used as a regression gate in CI.

  python -m evals.check_gate ci_retrieval --min hit_rate=0.88 --min mrr=0.75
  python -m evals.check_gate agent_final --min correctness=0.8 --min faithfulness=0.9 --group lookup
"""
import argparse
import json
import sys

from evals.run_eval import RESULTS


def check(summary: dict, minimums: dict[str, float]) -> list[tuple[str, float | None, float, bool]]:
    rows = []
    for key, minimum in minimums.items():
        value = summary.get(key)
        rows.append((key, value, minimum, value is not None and value >= minimum))
    return rows


def parse_mins(items: list[str]) -> dict[str, float]:
    out = {}
    for item in items:
        key, _, val = item.partition("=")
        if not key or not val:
            raise SystemExit(f"--min expects name=value, got '{item}'")
        out[key] = float(val)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", help="results file name without .json")
    ap.add_argument("--min", action="append", default=[], metavar="METRIC=VALUE")
    ap.add_argument("--group", default="all", help="summary group to check (all, lookup, yaml, ...)")
    args = ap.parse_args()
    summary = json.loads((RESULTS / f"{args.name}.json").read_text(encoding="utf-8"))["summary"][args.group]
    rows = check(summary, parse_mins(args.min))
    print(f"Gate for '{args.name}' ({args.group}, n={summary.get('n')}):")
    for key, value, minimum, ok in rows:
        print(f"  {'PASS' if ok else 'FAIL'}  {key} = {'missing' if value is None else value}  (minimum {minimum})")
    if not all(ok for *_, ok in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
