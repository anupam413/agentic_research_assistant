# Transformers and self-attention

The Transformer architecture was introduced by Vaswani et al. in the 2017 paper "Attention Is All You Need". It replaced recurrence and convolutions with attention, which made training far more parallel.

## Scaled dot-product attention

Attention maps a query and a set of key-value pairs to an output. The Transformer computes softmax(QK^T / sqrt(d_k)) V. The dot products are divided by the square root of the key dimension d_k because large dot products push the softmax into regions with extremely small gradients.

## Multi-head attention

Instead of a single attention function, the model runs several attention heads in parallel on learned projections of the queries, keys and values, then concatenates the results. The base Transformer model used 8 attention heads with a model dimension of 512, and both the encoder and the decoder had 6 layers.

## Positional information and cost

Attention by itself has no notion of word order, so the original model added sinusoidal positional encodings to the input embeddings. Self-attention compares every token with every other token, so its time and memory cost grow quadratically with sequence length. This quadratic cost motivates techniques such as FlashAttention and the KV cache optimizations used in LLM serving systems.
