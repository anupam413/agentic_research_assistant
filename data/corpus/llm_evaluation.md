# Evaluating LLM applications

## RAG metrics

RAGAS (Es et al., 2023) proposed reference-free metrics for retrieval-augmented generation: faithfulness (whether the claims in the answer are supported by the retrieved context), answer relevance (whether the answer addresses the question) and context relevance (whether the retrieved context is focused on what the question needs). Faithfulness is usually computed by splitting the answer into claims and checking each one against the context.

## LLM-as-a-judge

Zheng et al. (2023) studied strong LLMs as judges using MT-Bench and Chatbot Arena. They found that GPT-4 judgments agreed with human preferences over 80% of the time, about the same level as agreement between humans. They also documented judge biases: position bias (favoring an answer because of where it appears), verbosity bias (favoring longer answers) and self-enhancement bias (favoring answers produced by the judge's own model).

## Calibrating judges

A judge should be checked against human labels before its scores are trusted. Cohen's kappa measures agreement beyond chance, and precision and recall show whether the judge misses failures or raises false alarms. Agent evaluations also need task-specific checks, such as whether the right tools were called with valid arguments.
