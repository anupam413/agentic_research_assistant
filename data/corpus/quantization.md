# Quantization for LLM inference

Quantization stores weights, and sometimes activations, with fewer bits. Weight-only INT4 quantization stores each weight in 4 bits instead of 16, which cuts weight memory by about 4 times. Because single-stream decoding is usually limited by memory bandwidth, smaller weights also speed up generation.

## GPTQ

GPTQ (Frantar et al., 2022) is a one-shot post-training method that quantizes weights layer by layer, using approximate second-order information to compensate for rounding error. The authors quantized 175B-parameter models to 3 or 4 bits per weight in about four GPU hours with little loss in perplexity.

## AWQ

AWQ, activation-aware weight quantization (Lin et al., 2023), observes that a small fraction of weights, about 1%, matters most, and identifies these salient channels from activation magnitudes rather than weight magnitudes. Instead of keeping them in higher precision, AWQ scales those channels before quantization to protect them. AWQ received a best paper award at MLSys 2024.

## GGUF and llama.cpp

llama.cpp uses the GGUF file format. Its k-quant types, such as Q4_K_M, quantize weights in blocks with per-block scales and mix precisions across tensors, which makes 4-bit models practical on CPUs and laptops. Lower bit widths reduce memory and cost but can hurt accuracy, so quantized models should be evaluated on the target task.
