"""Run several systems retrieval-only on the whole eval set (free, no LLM calls) and print the ablation table.

  python -m evals.run_experiments                       # all systems
  python -m evals.run_experiments --systems baseline hybrid reranked
Results are saved as evals/results/<system>_retrieval.json.
"""
import argparse
import time

from evals import compare
from evals.run_eval import RESULTS, config_snapshot, evaluate_one, load_eval_set, save
from evals.systems import SYSTEMS
from src import config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="*", default=list(SYSTEMS))
    ap.add_argument("--k", type=int, default=config.TOP_K)
    ap.add_argument("--tag", default="", help="suffix for result files, e.g. _minilm when you change RERANK_MODEL")
    args = ap.parse_args()

    from tqdm import tqdm
    questions = load_eval_set()
    done = []
    for name in args.systems:
        system, records, t0 = SYSTEMS[name], {}, time.time()
        for q in tqdm(questions, desc=name):
            records[q["id"]] = evaluate_one(q, system, args.k, retrieval_only=True)
        save(RESULTS / f"{name}{args.tag}_retrieval.json", config_snapshot(args.k, name), records)
        done.append(f"{name}{args.tag}_retrieval")
        print(f"{name}: {time.time() - t0:.0f}s total")
    print()
    compare.main(done)


if __name__ == "__main__":
    main()
