"""Show how the agent's router rewrites eval questions (one small LLM call each, no retrieval).

  python -m evals.show_queries q019 q021 q057 q044 q058 q071
"""
import sys

from evals.run_eval import load_eval_set


def main(ids: list[str]):
    from src.agent.graph import Agent

    agent = Agent(retrieve_fn=lambda q, k: [])  # retrieval is never used here
    questions = {q["id"]: q for q in load_eval_set()}
    for qid in ids:
        q = questions[qid]
        out = agent.route({"question": q["question"], "history": [], "trace": []})
        print(f"{qid} [{q['type']}]")
        print(f"  original : {q['question']}")
        print(f"  rewritten: {out['query']}   (intent: {out['intent']})")
        print(f"  expected pages: {[s.split('/')[-1] for s in q['expected_sources']]}\n")


if __name__ == "__main__":
    main(sys.argv[1:])
