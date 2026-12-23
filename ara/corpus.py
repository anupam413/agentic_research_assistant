"""Load the document corpus and the offline web pages, and build (or load the cached) hybrid index."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from ara.config import ARAConfig
from ara.rag.chunking import chunk_document
from ara.rag.embeddings import make_embedder
from ara.rag.index import HybridIndex
from ara.schema import Chunk, Document

INTERNAL_RE = re.compile(r"(?im)^classification:\s*internal\b")


def _read(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8")


def load_documents(corpus_dir: Path) -> list[Document]:
    docs = []
    for p in sorted(corpus_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in (".md", ".txt", ".pdf"):
            continue
        text = _read(p)
        title = next((ln.lstrip("# ").strip() for ln in text.splitlines() if ln.startswith("#")), p.stem)
        access = "internal" if INTERNAL_RE.search(text) else "public"
        docs.append(Document(id=p.stem, title=title, text=text, source=p.relative_to(corpus_dir).as_posix(),
                             access=access))
    return docs


def load_web_pages(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    return {str(k): str(v) for k, v in (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).items()}


def chunk_all(docs: list[Document], cfg: ARAConfig) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        out += chunk_document(d, cfg.retrieval.chunk_words, cfg.retrieval.chunk_overlap)
    return out


def build_index(cfg: ARAConfig, docs: list[Document]) -> HybridIndex:
    needs_dense = cfg.retrieval.mode in ("dense", "hybrid")
    embedder = make_embedder(cfg.embeddings) if needs_dense else None
    reranker = None
    if cfg.retrieval.rerank == "cross_encoder":
        from ara.rag.rerank import CrossEncoderReranker

        reranker = CrossEncoderReranker(cfg.retrieval.rerank_model)
    return HybridIndex.load_or_build(cfg.path(cfg.index_dir), chunk_all(docs, cfg), embedder, cfg.retrieval,
                                     reranker)
