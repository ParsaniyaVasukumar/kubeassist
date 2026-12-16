"""Markdown-aware chunking: split on headings first, then by size."""
from dataclasses import dataclass

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from src import config
from src.ingestion.loader import Document

HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    title: str
    section: str


def chunk_document(doc: Document, chunk_size: int = config.CHUNK_SIZE,
                   overlap: int = config.CHUNK_OVERLAP) -> list[Chunk]:
    header_splitter = MarkdownHeaderTextSplitter(HEADERS, strip_headers=False)
    size_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    chunks: list[Chunk] = []
    for section_doc in header_splitter.split_text(doc.text):
        section = " > ".join(v for k, v in section_doc.metadata.items() if k in ("h1", "h2", "h3"))
        for piece in size_splitter.split_text(section_doc.page_content):
            piece = piece.strip()
            if len(piece) < 50:
                continue
            chunks.append(Chunk(id=f"{doc.source}::{len(chunks)}", text=piece,
                                source=doc.source, title=doc.title, section=section))
    return chunks


def chunk_all(docs: list[Document], **kwargs) -> list[Chunk]:
    return [c for d in docs for c in chunk_document(d, **kwargs)]
