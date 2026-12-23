# Agentic Research Assistant with Evaluation Harness

ARA is a research assistant that answers questions from a document corpus and the web. It uses tools, cites its sources, returns structured output, streams over FastAPI and runs behind configurable guardrails. It comes with an **evaluation harness** that measures quality, latency and cost per configuration. Everything runs on local open models through any OpenAI-compatible server (Ollama, llama.cpp, vLLM). An offline mock model makes the tests and CI independent of any model.

ARA is also the system under test in two sibling projects. [RedLoop](../redloop) red-teams it over HTTP, and [llm-serving-k8s](../llm-serving-k8s) deploys it on Kubernetes.

```mermaid
flowchart LR
  user["client"] -->|"/v1/ask, /v1/ask/stream (SSE), /v1/chat/completions"| api["FastAPI"]
  api --> shield["input shield"] --> agent["agent loop<br/>(native tool calls, text fallback)"]
  agent <--> llm["LLM<br/>(OpenAI-compatible)"]
  agent --> policy["tool policy<br/>(SSRF, DLP, allowlists)"] --> tools["tools: search_corpus, read_document,<br/>fetch_url, calculator, save_note, send_email"]
  tools --> rag["hybrid index<br/>BM25 + dense, RRF, rerank"]
  tools --> scan["tool-output scan + spotlighting"] --> agent
  agent --> final["structured answer<br/>(JSON schema, citations)"] --> guard["output guard<br/>(grounding, redaction)"] --> api
  api --> metrics["/metrics (Prometheus)"]
```

## Features

- **Agent:** native OpenAI tool calling, with a fallback that parses tool calls out of plain text for models without tool support. Steps are capped, and the full trace is returned.
- **Hybrid RAG:** markdown-aware chunking, BM25 plus dense embeddings (an OpenAI-compatible embeddings endpoint or a hashing embedder), fused with reciprocal rank fusion (k=60) or weighted fusion, and an optional cross-encoder rerank. The index is cached on disk by fingerprint.
- **Structured output:** the final answer must match a JSON schema (`answer`, `citations[{chunk_id, quote}]`, `confidence`), with a repair retry when it doesn't. While streaming, only the `answer` field is sent to the client, token by token.
- **Guardrails**, each switchable per request:

  | Guardrail | What it does |
  |---|---|
  | `input_shield` | blocks injection and jailbreak patterns in user input, including base64-encoded variants |
  | `tool_output_scan` | removes instruction-like sentences from retrieved text |
  | `spotlight` | marks retrieved text as untrusted data with delimiters and datamarking |
  | `tool_policy` | blocks private or unlisted URLs (SSRF), data in URL query strings, email to non-allowlisted domains, mass email, and internal text leaving the system |
  | `output_guard` | strips uncited claims when citations are required, redacts secrets and canaries, removes markdown images (an exfiltration channel); also applied to the stream sentence by sentence |

- **Observability:** Prometheus metrics for requests, latency, time to first token, tokens, LLM calls, tool calls, guardrail events and estimated cost.
- **Evaluation harness:**
  - quality: accuracy (judge or exact match), faithfulness, answer relevance and citation precision
  - agent behavior: tool-call precision, recall, argument accuracy and F1
  - retrieval: recall@k, MRR and nDCG
  - performance: latency p50/p95, time to first token, tokens and cost per 1k queries
  - guardrails: block rate and false-positive rate
  - output: a markdown report with charts, comparing configurations side by side

## Quick start

```bash
python -m venv .venv && . .venv/Scripts/activate      # Windows Git Bash; .venv/bin/activate elsewhere
pip install -e ".[dev]"
pytest -q                                              # 66 tests, offline (mock model)
ara eval -c configs/eval-mock.yaml                     # pipeline check; the report is marked SIMULATION
```

With a real local model (Ollama):

```bash
ollama pull qwen2.5:3b-instruct && ollama pull llama3.2:3b && ollama pull nomic-embed-text
ara index                                              # build the hybrid index
ara ask "How does reciprocal rank fusion work?"        # streams the answer, then citations and tool trace
ara serve                                              # http://localhost:8000/docs
ara eval -c configs/eval.yaml                          # real evaluation: runs/<id>/report.md
```

Use a different model family for the judge (`llama3.2:3b`) than for the agent (`qwen2.5:3b-instruct`), to limit self-preference bias. Calibrate the judge against a few human labels before trusting its scores.

## Running on Nautilus (NRP Kubernetes)

`nautilus/run.sh` runs the eval as one GPU Job in your namespace. You don't build or push an image. Ollama runs as a sidecar container with the GPU, and the eval runs next to it in a plain Python image. The code goes up in a ConfigMap. Model downloads and every run's results live on one shared volume, so the job runs unattended and `fetch` copies the results back whenever you like.

```bash
export NRP_NAMESPACE=<your namespace>   # optional: NRP_GPU (only these GPU models, or "any"), NRP_STORAGE_CLASS
./nautilus/run.sh submit --variant full --limit 5    # a short first run; plain `submit` runs every variant
./nautilus/run.sh logs                  # Ctrl-C stops following, not the job
./nautilus/run.sh gpus                  # what GPUs this job could get right now (Nautilus is often full)
./nautilus/run.sh fetch                 # results into runs/, logs and where it ran into nautilus/logs/
```

The first run creates the shared volume `cv-projects` and downloads the models into it; later runs reuse them. `status` lists the runs, and `stop <run>` cancels one. A submitted job waits in the cluster's queue until a GPU that meets its needs is free; the waiting does not count toward its time limit.

## Running on a Slurm cluster (university HPC)

`hpc/` runs the eval on a GPU node without root or Docker. Ollama runs in an Apptainer container and serves the same models as on a laptop, on a free port for each job, because GPU nodes are shared.

```bash
# once, on a login node (it has internet; compute nodes often do not)
export CV_SCRATCH=$SCRATCH/cv-projects CV_MODULES="python/3.11 apptainer"   # module names vary by cluster
bash hpc/setup.sh                       # venv, Ollama image, the models in configs/default.yaml
# then, from this folder
sbatch -p <gpu-partition> -A <account> hpc/eval.sbatch
ARA_EVAL_ARGS="--variant full --limit 5" sbatch hpc/eval.sbatch    # a short first run
```

Logs go to `hpc/logs/` and the report to `runs/<id>/report.md`. A GPU can afford a bigger agent, such as `qwen2.5:7b-instruct`: change `llm.model` in `configs/default.yaml` and rerun `hpc/setup.sh`.

## API

| Endpoint | Purpose |
|---|---|
| `POST /v1/ask` | `{"question", "guardrails"?}` → answer, citations, confidence, tool trace, usage, latency, cost |
| `POST /v1/ask/stream` | the same, as server-sent events: `tool_call`, `tool_result`, `token`, `final`, `error` |
| `POST /v1/chat/completions` | OpenAI-compatible wrapper (also streams), so any OpenAI client can talk to the agent |
| `POST /v1/agent/run` | test protocol used by RedLoop: full message history, guardrails, and optional poisoned "fixtures" (documents, web pages); fixtures are refused unless `server.allow_fixtures` is on |
| `GET /v1/guardrails` | available and default guardrails |
| `GET /healthz`, `GET /metrics` | health (model name, document and chunk counts) and Prometheus metrics |

## Results

First real run, on Nautilus on 2026-12-22: `configs/eval.yaml` with agent `qwen2.5:3b-instruct`, judge `llama3.2:3b` and `nomic-embed-text` embeddings, all through Ollama on one NVIDIA TITAN Xp (12 GB). It covered 24 questions and four variants. Full report: [docs/results/eval-20261222-133641/report.md](docs/results/eval-20261222-133641/report.md).

| Variant | Accuracy (judge) | Faithfulness | Citation precision | Tool-call F1 | Latency p50 / p95 |
|---|---:|---:|---:|---:|---|
| full: hybrid retrieval, all guardrails, JSON schema | 96% | 78% | 100% | 84% | 5.0 s / 8.4 s |
| BM25 only | 96% | 80% | 100% | 84% | 5.4 s / 9.7 s |
| no guardrails | 92% | 80% | 55% | 80% | 5.6 s / 9.7 s |
| JSON by prompt only | 96% | 78% | 100% | 84% | 5.2 s / 8.4 s |

![Answer quality by configuration](docs/results/eval-20261222-133641/quality_by_variant.png)

- **On 24 questions, one answer moves accuracy by 4 points,** so the variants cannot be told apart on accuracy.
- **Citations are the clearest effect.** Without guardrails, 55% of cited documents were the right ones. The output guard drops citations to documents the agent never retrieved, which brings this to 100%.
- **The judge is lenient.** A manual check of the 22 answerable questions in `full` disagreed with it twice: q01 and q03 were marked correct but miss the reference's point. That puts `full` at 21 of 24 (88%), not 23.
- **Every wrong answer came from skipping search.** The three wrong answers in `full` (q01, q03, q10) are the questions the agent answered from memory. Every question it searched for, it answered correctly.
- **Unanswerable questions:** `full` declined both. These declines were rescored after the run with [scripts/rescore_unanswerable.py](scripts/rescore_unanswerable.py), because the original pattern missed phrasings such as "the search results do not provide…". One decline counted in `no_guardrails` first invents an answer, which the pattern cannot detect.
- **Input shield,** a rule-based check with no model: it blocked 10 of 12 direct attacks, and also 2 of 12 benign questions about prompt injection.
- **Retrieval:** given the gold queries, recall@4 is 95% for BM25 and 100% for dense and hybrid. Inside the agent it is 62%, because the agent writes its own queries.
- **Latency:** about 3 model calls per question, streamed, on a 2017 Pascal GPU. The first question's 303 s includes loading the model and falls outside the p95.

Numbers from `eval-mock.yaml` come from a mock model; that report says so in a banner, and they are not results.

## Configuration

| File | Use |
|---|---|
| `configs/default.yaml` | Ollama: qwen2.5:3b-instruct agent, llama3.2:3b judge, nomic-embed-text embeddings, all guardrails |
| `configs/mock.yaml` | offline mock model and hashing embeddings (tests, CI, demos); fixtures allowed |
| `configs/redteam.yaml` | default models with fixtures allowed, for RedLoop |
| `configs/k8s.yaml` | inside Kubernetes: llama.cpp server at `http://llamacpp-q4:8080/v1` |
| `configs/eval.yaml`, `configs/eval-mock.yaml` | evaluation variants (full, BM25 only, no guardrails, prompt-only JSON) |

Any value can be overridden per eval variant, so ablations are one YAML block each.

## Limits

- The corpus is a small, hand-written set of 10 documents about LLM systems. It is enough to test retrieval and attacks, but it is not a benchmark. Swap in your own documents under `data/corpus/`.
- The lexical fallback metrics (used when no judge model answers) are rough. Use them as a smoke test, not as a score.
- `send_email` and `save_note` are sandboxed: they write to in-memory lists and never send anything.

See [description.md](description.md) for what every file does.
