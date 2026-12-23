"""Dense embeddings: an OpenAI-compatible /v1/embeddings endpoint (e.g. Ollama nomic-embed-text), or a
deterministic feature-hashing embedder that needs no model (offline tests and the mock config)."""

from __future__ import annotations

import re
import zlib
from typing import Literal, Protocol

import numpy as np

from ara.config import EmbeddingConfig

Kind = Literal["query", "doc"]


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str], kind: Kind = "doc") -> np.ndarray: ...


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return (m / np.where(norms == 0, 1.0, norms)).astype(np.float32)


class HashingEmbedder:
    """Word unigrams + character trigrams hashed into `dim` buckets with a sign bit. Captures lexical and
    sub-word similarity (e.g. 'quantize' ~ 'quantization'); a stand-in, not a semantic model."""

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _features(self, text: str) -> list[str]:
        words = re.findall(r"[a-z0-9]+", text.lower())
        grams = [f"#{w}#"[i: i + 3] for w in words for i in range(len(w))]
        return words + grams

    def embed(self, texts: list[str], kind: Kind = "doc") -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for f in self._features(text):
                h = zlib.crc32(f.encode("utf-8"))
                out[row, h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
        return _normalize(out)


class OpenAIEmbedder:
    def __init__(self, cfg: EmbeddingConfig):
        from openai import OpenAI

        self.cfg = cfg
        self.name = f"openai:{cfg.model}"
        self.client = OpenAI(base_url=cfg.base_url, api_key=cfg.api_key, max_retries=1)

    def embed(self, texts: list[str], kind: Kind = "doc") -> np.ndarray:
        prefix = self.cfg.query_prefix if kind == "query" else self.cfg.doc_prefix
        vecs: list[list[float]] = []
        for i in range(0, len(texts), self.cfg.batch_size):
            batch = [prefix + t for t in texts[i: i + self.cfg.batch_size]]
            resp = self.client.embeddings.create(model=self.cfg.model, input=batch)
            vecs += [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]
        return _normalize(np.array(vecs, dtype=np.float32))


def make_embedder(cfg: EmbeddingConfig) -> Embedder:
    if cfg.backend == "hashing":
        return HashingEmbedder(cfg.dim)
    return OpenAIEmbedder(cfg)
