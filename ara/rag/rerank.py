"""Optional cross-encoder reranker (pip install -e ".[rerank]"). It reads query and passage together, which is
more accurate than comparing two separate embeddings but slower, so it only rescores the fused candidates."""

from __future__ import annotations

from ara.schema import SearchHit


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, hits: list[SearchHit]) -> list[SearchHit]:
        if not hits:
            return hits
        scores = self.model.predict([(query, h.chunk.text) for h in hits])
        ranked = sorted(zip(hits, scores, strict=True), key=lambda t: -float(t[1]))
        return [h.model_copy(update={"score": float(s)}) for h, s in ranked]
