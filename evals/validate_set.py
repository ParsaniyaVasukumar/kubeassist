"""Sanity-check the eval set. Run after every edit.

  python -m evals.validate_set
"""
import json
import sys
from collections import Counter
from pathlib import Path

from src import config

VALID_TYPES = {"lookup", "multi_doc", "yaml", "unanswerable"}
FIELDS = {"id", "type", "question", "reference_answer", "expected_sources"}


def validate(items: list[dict], docs_root: Path | None = None) -> list[str]:
    errors, seen = [], set()
    for it in items:
        miss = FIELDS - it.keys()
        if miss:
            errors.append(f"{it.get('id', '?')}: missing fields {sorted(miss)}")
            continue
        if it["id"] in seen:
            errors.append(f"{it['id']}: duplicate id")
        seen.add(it["id"])
        if it["type"] not in VALID_TYPES:
            errors.append(f"{it['id']}: bad type '{it['type']}'")
        if it["type"] == "unanswerable" and it["expected_sources"]:
            errors.append(f"{it['id']}: unanswerable questions must have no expected_sources")
        if it["type"] != "unanswerable" and not it["expected_sources"]:
            errors.append(f"{it['id']}: answerable questions need expected_sources")
        if docs_root:
            for s in it["expected_sources"]:
                if not (docs_root / s).exists():
                    errors.append(f"{it['id']}: source not found: {s}")
    return errors


def main():
    items = json.loads((Path(__file__).parent / "eval_set.json").read_text(encoding="utf-8"))
    root = config.DOCS_DIR if config.DOCS_DIR.exists() else None
    if root is None:
        print("(docs folder not found, skipping source-path check)")
    errors = validate(items, root)
    print(f"{len(items)} questions:", dict(Counter(i["type"] for i in items)))
    if errors:
        print("\n".join(errors))
        sys.exit(1)
    print("Eval set OK")


if __name__ == "__main__":
    main()
