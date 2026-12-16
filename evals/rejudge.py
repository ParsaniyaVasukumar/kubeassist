"""Re-judge the answers of an existing results file with the configured JUDGE_PROVIDER (e.g. local Ollama).
No answers are regenerated, so it costs no answering-model tokens. Contexts are rebuilt by re-running
retrieval, which is deterministic for a fixed index. Also reports agreement with the original judge.

  python -m evals.rejudge --name baseline_v2 --limit 3        # smoke test
  python -m evals.rejudge --name baseline_v2                  # full (about 40 min with qwen2.5:7b)
  python -m evals.rejudge --name baseline_v2 --resume         # continue after an interruption
"""
import argparse
import json

from evals import metrics
from evals.run_eval import RESULTS, config_snapshot, load_eval_set, save
from evals.systems import SYSTEMS
from src import config


def needs_judging(rec: dict) -> bool:
    return rec["type"] != "unanswerable" and "answer" in rec and not rec.get("abstained", True)


def agreement(records: list[dict]) -> dict:
    """Compare new judge scores with the original ones, on records that have both."""
    out = {}
    for key in ("correctness", "faithfulness"):
        pairs = [(r[f"orig_{key}"], r[key]) for r in records
                 if r.get(f"orig_{key}") is not None and r.get(key) is not None]
        if pairs:
            out[key] = {
                "n": len(pairs),
                "exact_agreement": round(sum(a == b for a, b in pairs) / len(pairs), 3),
                "mean_original": round(sum(a for a, _ in pairs) / len(pairs), 3),
                "mean_new": round(sum(b for _, b in pairs) / len(pairs), 3),
            }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="results file to re-judge (without .json)")
    ap.add_argument("--out", help="output name (default: <name>_rejudged)")
    ap.add_argument("--system", default="baseline", choices=SYSTEMS, help="system that produced the answers")
    ap.add_argument("--k", type=int, default=config.TOP_K)
    ap.add_argument("--limit", type=int, help="only re-judge the first N answers")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    src = json.loads((RESULTS / f"{args.name}.json").read_text(encoding="utf-8"))
    out_path = RESULTS / f"{args.out or args.name + '_rejudged'}.json"
    questions = {q["id"]: q for q in load_eval_set()}
    system = SYSTEMS[args.system]

    done = {}
    if args.resume and out_path.exists():
        done = {r["id"]: r for r in json.loads(out_path.read_text(encoding="utf-8"))["records"]}
    snapshot = config_snapshot(args.k, args.system)
    snapshot["rejudged_from"] = args.name
    print(f"Judge: {config.JUDGE_PROVIDER} / {config.PROVIDERS[config.JUDGE_PROVIDER]['model']}")

    from tqdm import tqdm
    todo = [r for r in src["records"] if needs_judging(r) and r["id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    new: dict[str, dict] = dict(done)

    for rec in tqdm(todo, desc="re-judging"):
        q = questions[rec["id"]]
        hits = system["retrieve"](q["question"], args.k)
        if [h["source"] for h in hits] != [s["source"] for s in rec["retrieved"]]:
            print(f"\nWarning: retrieval for {rec['id']} differs from the original run (index changed?)")
        j = metrics.judge(q["question"], q["reference_answer"], hits, rec["answer"])
        new[rec["id"]] = {**rec, **j, "orig_faithfulness": rec.get("faithfulness"),
                          "orig_correctness": rec.get("correctness")}
        save(out_path, snapshot, {r["id"]: new.get(r["id"], r) for r in src["records"] if r["id"] in new})

    # records that need no judging are copied over unchanged (abstentions, unanswerable)
    final = {}
    for r in src["records"]:
        if r["id"] in new:
            final[r["id"]] = new[r["id"]]
        elif not needs_judging(r):
            final[r["id"]] = r
    save(out_path, snapshot, final)
    judged = [r for r in final.values() if "orig_correctness" in r]
    print(f"\nSaved {len(final)} records to {out_path} ({len(judged)} re-judged)")
    print("Agreement with the original judge:", json.dumps(agreement(judged), indent=2))
    from evals.run_eval import print_summary
    print_summary(metrics.summarize(list(final.values())))


if __name__ == "__main__":
    main()
