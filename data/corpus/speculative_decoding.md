# Speculative decoding

Autoregressive decoding produces one token per forward pass of the large model, which leaves the hardware underused. Speculative decoding, proposed independently by Leviathan et al. at Google (2023) and Chen et al. at DeepMind (2023), uses a small, fast draft model to propose several tokens, then has the large target model check all of them in a single parallel forward pass.

Accepted tokens are kept and the first rejected token is resampled. A modified rejection sampling scheme guarantees that the output follows exactly the same distribution as the target model, so quality is unchanged. The speedup depends on how often the draft model's guesses are accepted. Leviathan et al. reported 2 to 3 times faster decoding on T5-XXL without changing the outputs.

Some variants avoid a separate draft model, for example by adding extra decoding heads to the target model (Medusa) or by drafting tokens from n-grams that already appear in the prompt. vLLM and llama.cpp both support speculative decoding.
