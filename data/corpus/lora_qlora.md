# LoRA and QLoRA: parameter-efficient fine-tuning

## LoRA

LoRA (Low-Rank Adaptation) was proposed by Hu et al. at Microsoft in 2021. It freezes the pretrained weights and injects trainable low-rank matrices into selected layers, usually the attention projections. For a weight matrix W, the update is written as delta W = BA, where B and A share a small inner dimension r called the rank. B is initialized to zero, so training starts exactly from the original model, and the update is scaled by alpha divided by r.

For GPT-3 175B, the authors report that LoRA reduces the number of trainable parameters by 10,000 times and the GPU memory requirement by 3 times compared with full fine-tuning. Because BA has the same shape as W, it can be merged into the frozen weight after training, so LoRA adds no inference latency. Common ranks are small, such as 4, 8 or 16.

## QLoRA

QLoRA (Dettmers et al., 2023) fine-tunes LoRA adapters on top of a base model quantized to 4 bits. It introduced the 4-bit NormalFloat (NF4) data type, double quantization of the quantization constants, and paged optimizers that absorb memory spikes. With QLoRA, a 65B-parameter model can be fine-tuned on a single 48 GB GPU. The resulting Guanaco models reached 99.3% of ChatGPT's performance level on the Vicuna benchmark.
