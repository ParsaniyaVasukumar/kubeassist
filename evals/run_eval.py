"""Run the evaluation set against a system and save results.

  python -m evals.run_eval --retrieval-only          # free, no LLM calls, ~1 min
  python -m evals.run_eval --limit 5                 # smoke test of the full pipeline
  python -m evals.run_eval --resume                  # continue after a rate-limit stop
  python -m evals.run_eval --system baseline --name baseline
"""
import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

from evals import metrics
from evals.systems import SYSTEMS
from src import config

HERE = Path(__file__).parent
EVAL_SET = HERE / "eval_set.json"
RESULTS = HERE / "results"


def load_eval_set(path: Path = EVAL_SET) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_one(q: dict, system: dict, k: int, retrieval_only: bool = False,
                 use_judge: bool = True, judge_fn=metrics.judge) -> dict:
    t0 = time.time()
    if retrieval_only:
        hits, answer = system["retrieve"](q["question"], k), ""
    else:
        res = system["answer"](q["question"], k)
        hits, answer = res["sources"], res["answer"]
    latency = round(time.time() - t0, 2)

    files = [h["source"] for h in hits]
    answerable = q["type"] != "unanswerable"
    rec = {
        "id": q["id"], "type": q["type"], "question": q["question"],
        "retrieved": [{"source": h["source"], "score": round(h["score"], 3)} for h in hits],
        "top_score": round(hits[0]["score"], 3) if hits else None,
        "latency_s": latency,
    }
    if answerable:
        rec["hit"], rec["rr"] = metrics.retrieval_metrics(files, q["expected_sources"])
    if retrieval_only:
        return rec

    rec["answer"] = answer
    if res.get("trace"):
        rec["trace"] = res["trace"]
    rec["abstained"] = metrics.is_abstain(answer)
    if answerable:
        if rec["abstained"]:
            rec["correctness"] = 0.0  # refused although the docs contain the answer
        elif use_judge:
            rec.update(judge_fn(q["question"], q["reference_answer"], hits, answer))
    return rec


def config_snapshot(k: int, system: str = "") -> dict:
    snap = {
        "system": system,
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "llm_provider": config.LLM_PROVIDER,
        "llm_model": config.PROVIDERS[config.LLM_PROVIDER]["model"],
        "judge_provider": config.JUDGE_PROVIDER,
        "judge_model": config.PROVIDERS[config.JUDGE_PROVIDER]["model"],
        "embed_model": config.EMBED_MODEL,
        "rerank_model": config.RERANK_MODEL,
        "chunk_size": config.CHUNK_SIZE,
        "chunk_overlap": config.CHUNK_OVERLAP,
        "top_k": k,
    }
    try:
        from src.retrieval.vector_store import index_size
        snap["indexed_chunks"] = index_size()
    except Exception:
        pass
    return snap


def save(path: Path, snapshot: dict, records: dict):
    recs = list(records.values())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"config": snapshot, "summary": metrics.summarize(recs),
                                "records": recs}, indent=2, ensure_ascii=False), encoding="utf-8")


def print_summary(summary: dict):
    cols = ["n", "hit_rate", "mrr", "correctness", "faithfulness", "false_abstain", "abstain_acc", "latency_s"]
    print("\n| group | " + " | ".join(cols) + " |")
    print("|---|" + "---|" * len(cols))
    for g, s in summary.items():
        print(f"| {g} | " + " | ".join("-" if s.get(c) is None else str(s[c]) for c in cols) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="baseline", choices=SYSTEMS)
    ap.add_argument("--name", help="results file name (default: system name)")
    ap.add_argument("--k", type=int, default=config.TOP_K)
    ap.add_argument("--limit", type=int, help="only the first N questions")
    ap.add_argument("--types", nargs="*", help="only these question types")
    ap.add_argument("--ids", nargs="*", help="only these question ids, e.g. q004 q017")
    ap.add_argument("--retrieval-only", action="store_true", help="skip all LLM calls")
    ap.add_argument("--no-judge", action="store_true", help="generate answers but skip the LLM judge")
    ap.add_argument("--resume", action="store_true", help="skip questions already in the results file")
    ap.add_argument("--sleep", type=float, default=2.0, help="seconds between questions (rate limits)")
    args = ap.parse_args()

    name = args.name or (args.system + ("_retrieval" if args.retrieval_only else ""))
    out_path = RESULTS / f"{name}.json"
    questions = load_eval_set()
    if args.types:
        questions = [q for q in questions if q["type"] in args.types]
    if args.ids:
        questions = [q for q in questions if q["id"] in set(args.ids)]
    if args.limit:
        questions = questions[: args.limit]

    records: dict[str, dict] = {}
    if args.resume and out_path.exists():
        records = {r["id"]: r for r in json.loads(out_path.read_text(encoding="utf-8"))["records"]}
        print(f"Resuming: {len(records)} questions already done")

    snapshot = config_snapshot(args.k, args.system)
    system = SYSTEMS[args.system]
    todo = [q for q in questions if q["id"] not in records]
    uses_llm = not args.retrieval_only

    from tqdm import tqdm
    for q in tqdm(todo, desc=name):
        try:
            records[q["id"]] = evaluate_one(q, system, args.k, args.retrieval_only, not args.no_judge)
        except Exception as e:  # typically a rate limit after all retries
            print(f"\nStopped at {q['id']}: {type(e).__name__}: {e}")
            print("Progress is saved. Wait a bit (or switch provider) and re-run with --resume.")
            break
        save(out_path, snapshot, records)
        if uses_llm:
            time.sleep(args.sleep)

    save(out_path, snapshot, records)
    print(f"\nSaved {len(records)} records to {out_path}")
    print_summary(metrics.summarize(list(records.values())))


if __name__ == "__main__":
    main()
