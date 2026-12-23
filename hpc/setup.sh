#!/usr/bin/env bash
# One-time setup on a LOGIN node (it has internet; compute nodes often do not):
# venv with ARA installed, the Ollama container, and the models named in configs/default.yaml.
#   bash hpc/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source hpc/common.sh

ensure_venv
pip install --quiet -e .
ensure_ollama_image

models=$(ollama_models_of configs/default.yaml llm judge embeddings)
start_ollama "$CV_SCRATCH/ollama-setup.log"
trap 'kill $OLLAMA_PID 2>/dev/null || true' EXIT
for m in $models; do
  echo "pulling $m"
  ollama_cli pull "$m"
done
echo "ready: sbatch hpc/eval.sbatch"
