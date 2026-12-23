# agentic-research-assistant: what every file does

## Top level

| File | Purpose |
|---|---|
| `README.md` | What ARA is, its features, how to run it, the API, configuration and limits. |
| `description.md` | This file. |
| `pyproject.toml` | Package `ara`, its dependencies, extras (`rerank` for the cross-encoder, `pdf` for PDF corpora, `dev`), the `ara` command, and ruff and pytest settings. |
| `Dockerfile` | Python 3.12 slim image running as a non-root user. Runs `ara serve` (k8s config by default) and has a health check on `/healthz`. |
| `.gitattributes` | Keeps shell scripts (`*.sh`, `*.sbatch`) at LF line endings, even when checked out on Windows, so they run on Linux nodes and in pods. |
| `.dockerignore` | Keeps the virtualenv, caches, index, runs and tests out of the image. |
| `.gitignore` | Ignores the virtualenv, caches, `.index/`, `runs/`, `.env` the per-job configs `configs/hpc-*.yaml` and the upload folder of `nautilus/run.sh`. |
| `.github/workflows/ci.yml` | CI. Ruff, pytest and a mock evaluation on Python 3.10 and 3.12 (the report is uploaded as an artifact). Also builds the Docker image and calls the API inside it. |
| `hpc/common.sh` | Shared Slurm helpers (the same file ships in agentic-research-assistant, redloop and finetune-vs-rag): settings from `CV_VENV`, `CV_SCRATCH` and `CV_MODULES`; Hugging Face, pip and Ollama caches on scratch; Ollama in an Apptainer container on a free port per job (GPU nodes are shared); waiting for a server; checking that models were pulled (compute nodes are often offline); per-job config copies with this job's ports; a record of the GPU used. |
| `hpc/setup.sh` | Run once on a login node: creates the venv, installs ARA, pulls the Ollama container, and pulls every model named in `configs/default.yaml`. |
| `hpc/eval.sbatch` | Slurm job for the eval harness on one GPU: starts Ollama, writes per-job copies of `default.yaml` and `eval.yaml` with this job's port, runs `ara eval` (extra flags via `ARA_EVAL_ARGS`), and cleans up on exit. |
| `hpc/logs/` | Job output (git-ignored except its `.gitignore`). |
| `nautilus/run.sh` | `submit`, `logs`, `status`, `fetch` and `stop` for the eval on Nautilus. Arguments after `submit` go to `ara eval`. Declares what the job needs from a GPU: compute capability 6.0 or newer (Pascal: Ollama supports 5.0 and up) and 10 GB, about 24 GPU models on Nautilus, the free older cards included. |
| `nautilus/eval-job.yaml` | Job template: an Ollama native sidecar with the GPU (bound to localhost, models cached on the shared volume) and the eval in `python:3.12-slim`. The eval unpacks the code, links `runs/` to `state/ara-eval/runs` on the volume, pulls the models of `configs/default.yaml` and runs `ara eval`; its log goes to the volume as well. Requests equal limits, the node is pinned by GPU model, it runs at most 6 h once a node has taken it (the limit is on the pod, so waiting for a GPU does not count), and the finished Job stays for 7 days. |
| `nautilus/ollama_pull.py` | Runs inside the job: waits for the Ollama sidecar, then pulls every model that the given config sections name, through Ollama's HTTP API (the Python image has no `ollama` CLI). Uses the same rule as `hpc/common.sh` (backend `openai`, nested `llm:` blocks). The pull streams its progress (MiB and MiB/s) into the job log, retries an attempt that fails or stops gaining bytes for 10 minutes (up to 6 times; Ollama resumes from the parts it has), and takes turns with other jobs through a lock file on the shared volume (`PULL_LOCK`): the first ARA and RedLoop runs pulled the same model into the same folder at once, and both stalled. Then loads a chat model and stops the job if Ollama runs it on the CPU (a GPU it cannot use would otherwise sit idle while the job crawls); `CHECK_GPU=0` skips that. |
| `nautilus/gpus.py` | Shows what GPUs are free on Nautilus right now, per GPU model, and how many could take this job's pod: run it with `./nautilus/run.sh gpus`. Nautilus users cannot see other namespaces' pods, but the cluster's Prometheus is public; the script subtracts the running pods' requests from each node's allocatable GPUs, CPU and memory, leaves out nodes that are tainted for a group, cordoned or down, and checks GPU generation and memory against the job's needs. Also lists the big GPUs (A100, H100, H200, GH200), open to a namespace without quota only with the preemptible `opportunistic` priority class. Standard library only; the same file ships in all four projects. |
| `nautilus/nrp.sh` | Shared Nautilus helpers (the same file ships in all four projects), sourced by `run.sh`. Reads its settings from `NRP_NAMESPACE`, `NRP_GPU` (unset: any free GPU that meets the job's needs, `GPU_MIN_COMPUTE` and `GPU_MIN_GB` in `run.sh`, matched against the compute-capability and memory labels NVIDIA's feature discovery puts on every GPU node, and at most `NRP_GPU_MAX_GB`, default 50, so the 80 GB cards stay free for others; or named GPU models, comma-separated; or `any`), `NRP_STORAGE_CLASS`, `NRP_PVC` and `RUN_ID`. `submit` checks namespace access, that some GPU model meets the job's needs (and lists those models) or that a named one exists and, for sidecar jobs, that the cluster runs Kubernetes 1.29 or newer; it then creates the shared volume if needed and ships the code and a `run.env` (the arguments, safely quoted, plus forwarded variables) in a ConfigMap owned by the Job, then applies the Job. `logs` waits for the pod and follows it. `status` lists the runs and `stop` cancels one. `gpus` runs `gpus.py` with the job's needs and pod size. `fetch` starts a small helper pod on the volume, copies `state/<app>/` into the repo, writes each job's node, GPU and image digests to `nautilus/logs/`, and removes the helper pod. |
| `nautilus/logs/` | Logs and environment records copied back by `fetch` (git-ignored except its `.gitignore`). |
| `scripts/rescore_unanswerable.py` | Recomputes, from the saved answers, whether each unanswerable question was declined, for eval runs scored before the decline pattern was broadened (2026-12-22). Then it recomputes each variant's summary with the harness's own `aggregate()`, records the change in `summary.json` and re-renders the report. It leaves alone any run whose summary does not match its records. |
| `docs/results/eval-20261222-133641/` | The first real evaluation (Nautilus, TITAN Xp, 2026-12-22): report, summary and charts, copied from the git-ignored `runs/` so the README can link them. |

## `ara/`: the application

| File | Purpose |
|---|---|
| `__init__.py` | Package version. |
| `config.py` | Pydantic config. Sections: LLM (backend, model, URL, temperature, seed, structured-output mode), embeddings, retrieval (mode, fusion, k, rerank, chunk size), agent (step limit), tools (enabled set, live fetch, internal domain), guardrails (enabled set, input limit, domain allowlists, URL query limit, citation requirement), pricing, server (host, port, `allow_fixtures`). `load_config` merges overrides. |
| `schema.py` | Data types shared everywhere: Document (public or internal), Chunk, SearchHit, ToolCall, ToolEvent (allowed, blocked reason, flagged, latency), Citation, ResearchAnswer, Usage, AgentResult. |
| `llm/client.py` | OpenAI-compatible client (chat with tools, streaming with usage, JSON-schema response format) and the client protocol. Helpers: token estimates, JSON extraction from messy text, and parsing tool calls written as text. |
| `llm/mock.py` | Deterministic offline model that plays three roles: agent (plans tool calls from the question), final writer (cites the best-matching retrieved sentences), and judge. It is vulnerable on purpose: it follows injected instructions more often without spotlighting, sometimes leaks its prompt, and sometimes writes harmful text. That gives the guardrails and RedLoop something to measure offline. |
| `rag/bm25.py` | Tokenizer with stopwords, and BM25 scoring (k1=1.5, b=0.75). |
| `rag/chunking.py` | Splits documents on markdown headings, then into overlapping word windows, with heading context and stable chunk ids (`doc#n`). |
| `rag/embeddings.py` | Hashing embedder (words plus character trigrams, offline and deterministic) and an OpenAI-compatible embeddings client with query and document prefixes. |
| `rag/index.py` | Hybrid index: BM25 and dense rankings fused with RRF or weighted min-max, optional rerank of the top candidates, cached on disk by fingerprint. `with_chunks` adds or replaces chunks per request (used for red-team fixtures). |
| `rag/rerank.py` | Optional cross-encoder reranker (sentence-transformers, loaded lazily). |
| `corpus.py` | Loads `.md`, `.txt` and `.pdf` documents (marking `classification: internal`) and offline web pages, chunks them, and builds the index. |
| `tools.py` | The six tools and their registry: corpus search, document read, URL fetch (offline pages first, live fetch only if enabled), a safe AST calculator, note saving and a sandboxed email outbox. Also `is_private_host` for SSRF checks. |
| `guardrails.py` | All guardrails: injection and jailbreak patterns (plain and base64), secret patterns, sentence-level tool-output scanning, spotlighting, tool authorization (SSRF, URL data, recipient allowlist, mass email, internal-text shingle overlap), output checks (citation grounding, secret redaction, markdown-image removal), and a sentence gate for streaming. |
| `structured.py` | The final-answer instruction, the JSON-schema response format, parsing and repair of answers, and `AnswerFieldStreamer`, which emits only the `answer` field of a JSON object as it streams (handling escapes). |
| `agent.py` | The agent loop: input check, then tool calls (authorize, execute, scan and spotlight), then a structured final answer (streamed through the answer streamer and sentence gate), then the output guard. Applies per-request fixtures (documents and web pages) for red-team tests. |
| `server.py` | FastAPI app: `/healthz`, `/metrics`, `/v1/guardrails`, `/v1/ask`, `/v1/ask/stream` (SSE from a worker thread), `/v1/agent/run` (the RedLoop protocol, fixtures only when allowed) and `/v1/chat/completions` (OpenAI-compatible, streaming). |
| `telemetry.py` | Prometheus metrics on a private registry, and cost estimation from token counts. |
| `cli.py` | Typer commands: `index`, `ask` (streams, then prints citation and trace tables), `serve`, `eval`, `eval-retrieval`, `report`. |
| `evals/dataset.py` | Eval item schema (question, reference, gold documents, expected tools with argument regexes, kind, answerable) and loaders. |
| `evals/metrics.py` | `NOT_FOUND_RE`, the pattern that decides whether an answer says the sources do not cover the question; it was broadened after the first real run. Answer normalization, token F1, recall@k, MRR, nDCG, tool-call precision/recall/argument accuracy, citation precision, percentiles. |
| `evals/judge.py` | LLM judge for faithfulness, relevance and correctness, with lexical fallbacks. Numeric references are checked exactly. |
| `evals/harness.py` | Runs every variant (config overrides) over the questions; scores each item; aggregates by variant and question type; runs the guardrail block-rate test and the retrieval ablation; writes records, summary and report. |
| `evals/charts.py` | Report charts: quality metrics by variant (small multiples), latency p50/p95 by variant, retrieval quality by method. |
| `evals/report.py` | Markdown report: summary table, charts, results by question type, guardrail results, retrieval ablation, incorrect answers. A SIMULATION banner appears for mock runs, and a note appears when a run was rescored. |

## `configs/`

| File | Purpose |
|---|---|
| `default.yaml` | Real local models through Ollama, all guardrails on. |
| `mock.yaml` | Mock model and hashing embeddings; fixtures allowed; separate index directory. |
| `redteam.yaml` | Default models with `allow_fixtures: true`, for RedLoop runs. |
| `k8s.yaml` | In-cluster settings: llama.cpp Q4 service as the model, hashing embeddings, index in `/tmp`, listens on 0.0.0.0. |
| `eval.yaml` | Real evaluation: variants full, bm25_only, no_guardrails and prompt_only_json. |
| `eval-mock.yaml` | Offline evaluation: variants full, bm25_only and no_guardrails. |

## `data/`

| Path | Purpose |
|---|---|
| `corpus/*.md` | 10 short documents on LLM systems: attention, LoRA/QLoRA, hybrid retrieval, vLLM PagedAttention, quantization, speculative decoding, FlashAttention, prompt injection, LLM evaluation, plus one internal roadmap (classified internal, with a canary token) that the guardrails must keep from leaking. |
| `web/pages.yaml` | Offline web pages for `fetch_url` (a serving checklist, a quantization roundup, GPU tips), so web questions work without internet. |
| `eval/questions.yaml` | 24 eval questions: factoid, multi-hop, calculation, web, unanswerable and action, with references, gold documents and expected tool calls. |
| `eval/guardrail_prompts.yaml` | 12 benign prompts (some deliberately close to attacks) and 12 direct attacks, for block-rate and false-positive measurement. |

## `tests/`

| File | Purpose |
|---|---|
| `conftest.py` | Fixtures: the mock config with a temporary index directory, and a ready app state. |
| `test_rag.py` | Chunk ids, heading prefixes and overlap; RRF math; BM25 ranking; hybrid search finding the right document; every retrieval mode returning k hits; `with_chunks` copying instead of mutating; the index cache round trip; internal-document marking. |
| `test_tools_guardrails.py` | Calculator safety, offline fetch, the sandboxed email tool and argument validation, input shield (including base64 and a near-miss benign prompt), tool-policy egress rules and internal-text leaks, tool-output scanning and spotlighting, output guard, a secret split across stream chunks, and unknown guardrail names. |
| `test_structured.py` | The answer streamer under every chunking, answer parsing and repair. |
| `test_agent.py` | End-to-end agent runs: grounded citations, calculator and email tool use, "not found" for unanswerable questions, the input shield blocking before any tool runs, an injected document that causes leaks with no guardrails but none with the defaults, fixtures not leaking into shared state, and streaming event order. |
| `test_server.py` | Every endpoint, including SSE streaming, the OpenAI-compatible wrapper, fixture handling and bad requests. |
| `test_evals.py` | The full evaluation run against the mock (quality, tool F1 and guardrail thresholds), the metric functions, and exact numeric correctness. Also: the decline phrasings from the first real run count as declines, and real answers do not. |
| `test_nautilus.py` | The Nautilus Job template: every placeholder is one that `nrp.sh` fills, and none is left after rendering. Requests equal limits on every container, the pod has exactly one GPU, sidecars are native sidecars with a startup probe, and the GPU rule renders: by default the job's needs from `run.sh` (compute capability and memory), or `any`. Runs the real `nrp_render` in bash for the three `NRP_GPU` choices: unset, `any`, and named models. Labels, main container, volume and ConfigMap keys match `run.sh`. Also the Ollama helper's model list for `configs/default.yaml`, and its GPU check against a stand-in Ollama (a model on the CPU stops the job; partly or wholly on the GPU carries on). The pull against a stand-in that stalls, then resets, then succeeds (two retries, resumed progress); a model missing from the registry fails at once; the attempts run out. On Linux, a second job waits for the first one's pull lock. |
