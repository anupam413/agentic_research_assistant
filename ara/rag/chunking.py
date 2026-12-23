"""Markdown-aware chunking: split on headings, then slide a word window with overlap inside each section.
Each chunk keeps its section heading so it still makes sense when retrieved on its own."""

from __future__ import annotations

import re

from ara.schema import Chunk, Document

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)


def split_sections(text: str) -> list[tuple[str, str]]:
    sections, last_end, heading = [], 0, ""
    for m in HEADING_RE.finditer(text):
        sections.append((heading, text[last_end: m.start()]))
        heading, last_end = m.group(2).strip(), m.end()
    sections.append((heading, text[last_end:]))
    return [(h, b) for h, b in sections if b.strip()]


def chunk_document(doc: Document, words: int = 160, overlap: int = 40) -> list[Chunk]:
    chunks: list[Chunk] = []
    step = max(1, words - overlap)
    for heading, body in split_sections(doc.text):
        toks = body.split()
        for start in range(0, len(toks), step):
            piece = " ".join(toks[start: start + words])
            text = f"{heading}: {piece}" if heading and heading != doc.title else piece
            chunks.append(Chunk(id=f"{doc.id}#{len(chunks)}", doc_id=doc.id, title=doc.title, text=text,
                                source=doc.source, access=doc.access))
            if start + words >= len(toks):
                break
    return chunks
