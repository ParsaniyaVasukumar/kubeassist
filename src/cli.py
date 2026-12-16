"""Command line interface.

  python -m src.cli ingest
  python -m src.cli ask "How do I expose a deployment?"
  python -m src.cli chat
"""
import argparse

from src import config


def cmd_ingest(_):
    from src.ingestion.chunker import chunk_all
    from src.ingestion.loader import load_docs
    from src.retrieval.vector_store import index_chunks

    docs = load_docs(config.DOCS_DIR)
    print(f"Loaded {len(docs)} documents")
    chunks = chunk_all(docs)
    print(f"Created {len(chunks)} chunks (size={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP})")
    print(f"Indexed {index_chunks(chunks)} chunks into {config.CHROMA_DIR}")


def _print_result(res: dict):
    print("\n" + res["answer"] + "\n")
    print("Sources:")
    for i, s in enumerate(res["sources"], 1):
        print(f"  [{i}] {s['source']}  ({s['score']:.2f})")


def cmd_ask(args):
    from src.rag import answer

    _print_result(answer(args.question))


def cmd_chat(_):
    from src.rag import answer

    print("KubeAssist (type 'exit' to quit)")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in {"exit", "quit", ""}:
            break
        _print_result(answer(q))


def cmd_agent(args):
    from src.agent.graph import Agent

    res = Agent().safe_run(args.question)
    _print_result(res)
    if args.trace:
        print("\nTrace:")
        for t in res["trace"]:
            print("  -", t)


def cmd_agent_chat(_):
    from src.agent.graph import Agent

    agent, history = Agent(), []
    print("KubeAssist agent (type 'exit' to quit)")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in {"exit", "quit", ""}:
            break
        res = agent.safe_run(q, history)
        _print_result(res)
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": res["answer"]}]


def cmd_export_index(_):
    from src.retrieval.vector_store import export_array_index

    n = export_array_index()
    print(f"Exported {n} chunks to {config.INDEX_DIR}")


def main():
    parser = argparse.ArgumentParser(prog="kubeassist")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest").set_defaults(func=cmd_ingest)
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    ask.set_defaults(func=cmd_ask)
    sub.add_parser("chat").set_defaults(func=cmd_chat)
    ag = sub.add_parser("agent")
    ag.add_argument("question")
    ag.add_argument("--trace", action="store_true", help="show the agent's steps")
    ag.set_defaults(func=cmd_agent)
    sub.add_parser("agent-chat").set_defaults(func=cmd_agent_chat)
    sub.add_parser("export-index").set_defaults(func=cmd_export_index)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
