# vLLM and PagedAttention

vLLM is an LLM serving engine from UC Berkeley, described by Kwon et al. in "Efficient Memory Management for Large Language Model Serving with PagedAttention" (SOSP 2023).

## The KV cache problem

During generation, each request keeps a key-value (KV) cache that grows with every token. Earlier serving systems reserved contiguous memory for the maximum possible sequence length, which caused internal and external fragmentation. The vLLM paper reports that existing systems wasted 60% to 80% of KV cache memory this way.

## PagedAttention

PagedAttention stores the KV cache in fixed-size blocks that do not need to be contiguous in memory, much like virtual memory pages in an operating system. A block table maps each sequence's logical blocks to physical blocks. This cuts memory waste to under 4% and lets requests share blocks, for example across parallel samples of the same prompt. Because more requests fit in memory, vLLM improved throughput by 2 to 4 times over systems such as FasterTransformer and Orca at the same latency.

## Continuous batching

vLLM also uses iteration-level scheduling, often called continuous batching, which was introduced by the Orca system (Yu et al., OSDI 2022). New requests join the running batch at each decoding step instead of waiting for the whole batch to finish.
