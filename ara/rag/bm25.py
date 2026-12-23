"""Okapi BM25 over chunk texts (sparse, lexical retrieval). Strong on exact terms: names, codes, numbers."""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

STOPWORDS = frozenset(
    "a an the of to in on for and or is are was were be been being by with as at from that this it its what "
    "which who whom how why when where does do did can could would should will into than then them they their "
    "there these those about over under also such not no".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", (text or "").lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lengths = np.array([sum(tf.values()) for tf in self.tfs], dtype=float)
        self.avgdl = float(self.lengths.mean()) if len(self.lengths) else 0.0
        df: Counter[str] = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.tfs))
        if not self.tfs:
            return out
        terms = [t for t in tokenize(query) if t in self.idf]
        norm = self.k1 * (1 - self.b + self.b * self.lengths / (self.avgdl or 1.0))
        for t in set(terms):
            tf = np.array([d.get(t, 0) for d in self.tfs], dtype=float)
            out += self.idf[t] * tf * (self.k1 + 1) / (tf + norm)
        return out
