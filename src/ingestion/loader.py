"""Load Kubernetes markdown docs and clean Hugo-specific syntax."""
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
SHORTCODE = re.compile(r"\{\{[<%].*?[>%]\}\}", re.DOTALL)
MULTI_BLANK = re.compile(r"\n{3,}")

# Huge auto-generated reference sections add noise. Skip them.
EXCLUDE_PARTS = ("reference/kubernetes-api", "reference/generated", "reference/command-line-tools-reference")


@dataclass
class Document:
    source: str  # path relative to docs root, used for citations
    title: str
    text: str


def clean_markdown(raw: str) -> tuple[str, str]:
    """Return (title, cleaned_text)."""
    title = ""
    m = FRONT_MATTER.match(raw)
    if m:
        try:
            meta = yaml.safe_load(m.group(1)) or {}
            title = str(meta.get("title", "")) if isinstance(meta, dict) else ""
        except yaml.YAMLError:
            pass
        raw = raw[m.end():]
    text = SHORTCODE.sub("", raw)  # drop tags, keep the content between them
    text = MULTI_BLANK.sub("\n\n", text).strip()
    return title, text


def load_docs(root: Path) -> list[Document]:
    if not root.exists():
        raise FileNotFoundError(f"Docs folder not found: {root}. See README step 3.")
    docs = []
    for path in sorted(root.rglob("*.md")):
        rel = path.relative_to(root).as_posix()
        if any(part in rel for part in EXCLUDE_PARTS):
            continue
        title, text = clean_markdown(path.read_text(encoding="utf-8", errors="ignore"))
        if len(text) < 200:  # skip stubs
            continue
        docs.append(Document(source=rel, title=title or path.stem.replace("-", " ").title(), text=text))
    return docs
