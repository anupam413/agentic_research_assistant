# Retrieval-augmented generation and hybrid retrieval

## RAG

Retrieval-augmented generation (RAG) was introduced by Lewis et al. at Facebook AI Research in 2020. RAG combines a parametric memory, a pretrained sequence-to-sequence model (BART), with a non-parametric memory, a dense vector index of Wikipedia accessed with a neural retriever (DPR). Retrieval lets a model use knowledge that is not stored in its weights and makes answers easier to attribute to sources.

## Lexical and dense retrieval

BM25 is a sparse lexical ranking function. It scores documents by query-term frequency, with saturation controlled by the parameter k1 and document-length normalization controlled by b; typical settings are k1 between 1.2 and 2.0 and b = 0.75. Dense retrieval, such as Dense Passage Retrieval (Karpukhin et al., 2020), embeds queries and passages with dual encoders and ranks them by vector similarity. BM25 is strong on exact terms such as names and codes, while dense retrieval handles paraphrases.

## Hybrid retrieval and fusion

Hybrid retrieval runs both retrievers and merges their rankings. Reciprocal Rank Fusion (RRF), proposed by Cormack, Clarke and Buettcher in 2009, scores each document as the sum of 1 / (k + rank) over the input rankings, with k = 60 in the original paper. RRF needs no score calibration between retrievers. A cross-encoder reranker can then rescore the top candidates by reading the query and passage together, which is more accurate than a bi-encoder but slower.
