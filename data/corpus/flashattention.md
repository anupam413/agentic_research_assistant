# FlashAttention

FlashAttention (Dao et al., 2022) is an exact attention algorithm that is IO-aware: it accounts for reads and writes between GPU high-bandwidth memory (HBM) and the much faster on-chip SRAM. Standard attention materializes the full N x N attention matrix in HBM, so memory traffic dominates its runtime.

FlashAttention splits the queries, keys and values into tiles, loads them into SRAM, and computes attention block by block with an online softmax, so the full attention matrix is never written to HBM. In the backward pass it recomputes attention instead of storing it. The result is exact attention, not an approximation, with memory use that grows linearly in sequence length.

The paper reported a 15% end-to-end speedup on BERT-large compared with the MLPerf 1.1 training record and a 3 times speedup on GPT-2 at sequence length 1K. FlashAttention-2 (2023) improved parallelism and work partitioning and is about 2 times faster than the first version.
