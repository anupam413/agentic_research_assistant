"""Hybrid retrieval: BM25 + dense vectors, merged with Reciprocal Rank Fusion (or weighted score fusion),
optionally reranked by a cross-encoder. The index is immutable; `with_chunks` returns an extended copy so
per-request fixtures never leak into the shared index."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ara.config import RetrievalConfig
from ara.rag.bm25 import BM25
from ara.rag.embeddings import Embedder
from ara.schema import Chunk, SearchHit


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """score(d) = sum over rankings of 1 / (k + rank(d)), rank starting at 1 (Cormack et al., 2009)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, 1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return scores


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    return np.zeros_like(x) if hi - lo < 1e-12 else (x - lo) / (hi - lo)


class HybridIndex:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None, cfg: RetrievalConfig,
                 vectors: np.ndarray | None = None, reranker=None):
        self.chunks = list(chunks)
        self.embedder = embedder
        self.cfg = cfg
        self.reranker = reranker
        self.bm25 = BM25([f"{c.title} {c.text}" for c in self.chunks])
        if vectors is None and embedder is not None and self.chunks:
            vectors = embedder.embed([f"{c.title}. {c.text}" for c in self.chunks], kind="doc")
        self.vectors = vectors

    def __len__(self) -> int:
        return len(self.chunks)

    def with_chunks(self, extra: list[Chunk], replace: list[Chunk] | None = None) -> HybridIndex:
        """Copy of the index with `extra` chunks added and `replace` chunks swapped in (matched by id)."""
        if not extra and not replace:
            return self
        chunks = list(self.chunks)
        dense = self.embedder is not None and self.vectors is not None
        vectors = self.vectors.copy() if dense else None
        pos = {c.id: i for i, c in enumerate(chunks)}
        for c in replace or []:
            chunks[pos[c.id]] = c
            if dense:
                vectors[pos[c.id]] = self.embedder.embed([f"{c.title}. {c.text}"], kind="doc")[0]
        if extra:
            if dense:
                vectors = np.vstack([vectors, self.embedder.embed([f"{c.title}. {c.text}" for c in extra], kind="doc")])
            chunks += extra
        return HybridIndex(chunks, self.embedder, self.cfg, vectors, self.reranker)

    def search(self, query: str, top_k: int | None = None, mode: str | None = None) -> list[SearchHit]:
        mode, k, cand = mode or self.cfg.mode, top_k or self.cfg.top_k, self.cfg.candidates
        if not self.chunks:
            return []
        bm = self.bm25.scores(query)
        bm_order = [int(i) for i in np.argsort(-bm, kind="stable")[:cand] if bm[i] > 0]
        dense_order: list[int] = []
        sims = np.zeros(len(self.chunks))
        if mode in ("dense", "hybrid") and self.vectors is not None and self.embedder is not None:
            q = self.embedder.embed([query], kind="query")[0]
            sims = self.vectors @ q
            dense_order = [int(i) for i in np.argsort(-sims, kind="stable")[:cand]]
        if mode == "bm25" or (mode == "hybrid" and not dense_order):
            scored = [(i, float(bm[i])) for i in bm_order]
        elif mode == "dense":
            scored = [(i, float(sims[i])) for i in dense_order]
        elif self.cfg.fusion == "weighted":
            mixed = self.cfg.alpha * _minmax(sims) + (1 - self.cfg.alpha) * _minmax(bm)
            pool = set(bm_order) | set(dense_order)
            scored = sorted(((i, float(mixed[i])) for i in pool), key=lambda t: -t[1])
        else:
            fused = reciprocal_rank_fusion([bm_order, dense_order], self.cfg.rrf_k)
            scored = sorted(fused.items(), key=lambda t: -t[1])
        bm_rank = {i: r for r, i in enumerate(bm_order, 1)}
        dn_rank = {i: r for r, i in enumerate(dense_order, 1)}
        hits = [SearchHit(chunk=self.chunks[i], score=s, bm25_rank=bm_rank.get(i), dense_rank=dn_rank.get(i))
                for i, s in scored[:cand]]
        if self.reranker is not None:
            hits = self.reranker.rerank(query, hits)
        return hits[:k]

    # ------------------------------------------------------------------ persistence
    @staticmethod
    def fingerprint(chunks: list[Chunk], embedder_name: str) -> str:
        h = hashlib.sha1(embedder_name.encode("utf-8"))
        for c in chunks:
            h.update(c.id.encode("utf-8"))
            h.update(c.text.encode("utf-8"))
        return h.hexdigest()

    def save(self, directory: Path, embedder_name: str) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        meta = {"fingerprint": self.fingerprint(self.chunks, embedder_name), "n": len(self.chunks)}
        (directory / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        if self.vectors is not None:
            np.save(directory / "vectors.npy", self.vectors)

    @classmethod
    def load_or_build(cls, directory: Path, chunks: list[Chunk], embedder: Embedder | None, cfg: RetrievalConfig,
                      reranker=None) -> HybridIndex:
        name = embedder.name if embedder else "none"
        meta_file, vec_file = directory / "meta.json", directory / "vectors.npy"
        if embedder is not None and meta_file.exists() and vec_file.exists():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if meta.get("fingerprint") == cls.fingerprint(chunks, name):
                return cls(chunks, embedder, cfg, np.load(vec_file), reranker)
        index = cls(chunks, embedder, cfg, None, reranker)
        if embedder is not None:
            index.save(directory, name)
        return index
