#!/usr/bin/env bash
# The eval harness on one GPU: Ollama serves the agent, judge and embedding models of configs/default.yaml.
#   sbatch hpc/eval.sbatch                                  # all variants
#   ARA_EVAL_ARGS="--variant full --limit 5" sbatch hpc/eval.sbatch
# Partition, account and GPU type: pass them to sbatch or set SBATCH_* (see hpc/common.sh).
#SBATCH --job-name=ara-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=hpc/logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
source hpc/common.sh
activate_venv
mkdir -p hpc/logs
gpu_report

start_ollama "hpc/logs/ollama-${SLURM_JOB_ID:-local}.log"
job="hpc-${SLURM_JOB_ID:-local}"
cleanup() { kill "$OLLAMA_PID" 2>/dev/null || true; rm -f "configs/$job-default.yaml" "configs/$job-eval.yaml"; }
trap cleanup EXIT
require_ollama_models $(ollama_models_of configs/default.yaml llm judge embeddings)

# Per-job configs: this job's Ollama port, everything else unchanged.
job_config configs/default.yaml "configs/$job-default.yaml" "s#localhost:11434#127.0.0.1:$OLLAMA_PORT#g"
job_config configs/eval.yaml "configs/$job-eval.yaml" "s#^base_config: configs/default.yaml#base_config: configs/$job-default.yaml#"

# shellcheck disable=SC2086  # ARA_EVAL_ARGS is a list of flags
ara eval -c "configs/$job-eval.yaml" ${ARA_EVAL_ARGS:-}
