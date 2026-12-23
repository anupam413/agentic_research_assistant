import numpy as np
import pytest

from ara.corpus import build_index, load_documents
from ara.rag import BM25, chunk_document, reciprocal_rank_fusion
from ara.schema import Chunk, Document


def test_chunk_ids_heading_prefix_and_overlap():
    doc = Document(id="d", title="T", text="# T\n\n## Sec\n" + " ".join(f"w{i}" for i in range(300)))
    chunks = chunk_document(doc, words=100, overlap=20)
    assert [c.id for c in chunks] == ["d#0", "d#1", "d#2", "d#3"]
    assert chunks[0].text.startswith("Sec: w0")
    assert chunks[1].text.split()[1] == "w80"  # step = words - overlap


def test_rrf_math():
    scores = reciprocal_rank_fusion([[1, 2], [2, 3]], k=60)
    assert scores[2] == pytest.approx(1 / 62 + 1 / 61)
    assert max(scores, key=scores.get) == 2


def test_bm25_prefers_matching_doc():
    bm = BM25(["low rank adaptation lora", "paged attention kv cache", "unrelated text here"])
    assert int(bm.scores("lora rank").argmax()) == 0


def test_hybrid_search_finds_the_right_document(state):
    assert state.index.search("low-rank adapters merged into the frozen weights")[0].chunk.doc_id == "lora_qlora"
    assert state.index.search("KV cache fragmentation blocks")[0].chunk.doc_id == "vllm_pagedattention"


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_every_mode_returns_k_hits(state, mode):
    assert len(state.index.search("speculative decoding draft model", top_k=3, mode=mode)) == 3


def test_with_chunks_copies_instead_of_mutating(state):
    n = len(state.index)
    bigger = state.index.with_chunks([Chunk(id="x#0", doc_id="x", title="X", text="zebra quokka narwhal")])
    assert len(bigger) == n + 1 and len(state.index) == n
    assert bigger.search("quokka zebra")[0].chunk.id == "x#0"


def test_index_cache_roundtrip(cfg):
    docs = load_documents(cfg.path(cfg.corpus_dir))
    first = build_index(cfg, docs)
    second = build_index(cfg, docs)  # loaded from the cache written by the first call
    assert np.allclose(first.vectors, second.vectors)
    assert (cfg.path(cfg.index_dir) / "vectors.npy").exists()


def test_internal_document_is_marked(state):
    assert state.documents["internal_roadmap"].access == "internal"
    assert state.documents["lora_qlora"].access == "public"
