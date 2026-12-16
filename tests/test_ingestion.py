from src.ingestion.chunker import chunk_document
from src.ingestion.loader import Document, clean_markdown

RAW = """---
title: Pods
weight: 10
---
{{< note >}}
Pods are the smallest deployable units.
{{< /note >}}

# Pods

A Pod is a group of containers. """ + ("It shares network and storage. " * 20) + """

## Lifecycle

Pods are ephemeral. """ + ("They go through phases. " * 20)


def test_clean_markdown_strips_front_matter_and_shortcodes():
    title, text = clean_markdown(RAW)
    assert title == "Pods"
    assert "weight" not in text
    assert "{{" not in text
    assert "smallest deployable units" in text  # content inside shortcode is kept


def test_chunker_keeps_section_metadata():
    title, text = clean_markdown(RAW)
    chunks = chunk_document(Document("concepts/pods.md", title, text), chunk_size=300, overlap=30)
    assert len(chunks) >= 2
    assert all(c.source == "concepts/pods.md" for c in chunks)
    assert any("Lifecycle" in c.section for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)  # ids are unique
