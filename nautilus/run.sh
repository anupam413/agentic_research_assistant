#!/usr/bin/env bash
# The eval harness as a Nautilus (NRP) GPU job: Ollama in a sidecar serves the models of configs/default.yaml;
# results land on the shared volume and come back with fetch. Settings: nautilus/nrp.sh.
#
#   export NRP_NAMESPACE=<your namespace>
#   ./nautilus/run.sh submit                               # all variants
#   ./nautilus/run.sh submit --variant full --limit 5      # arguments after submit go to `ara eval`
#   ./nautilus/run.sh logs [RUN_ID]                        # follow the newest (or the named) run
#   ./nautilus/run.sh status
#   ./nautilus/run.sh gpus                                 # free GPUs this job could get right now
#   ./nautilus/run.sh fetch                                # results into runs/, logs into nautilus/logs/
#   ./nautilus/run.sh stop RUN_ID
set -euo pipefail
cd "$(dirname "$0")/.."

APP=ara-eval                      # Job label and results folder (state/ara-eval/ on the volume)
MAIN=eval                         # the Job's main container
TEMPLATE=nautilus/eval-job.yaml
CODE=("code.tgz:.")               # what the run's ConfigMap carries, key:directory
FORWARD=()                        # environment variables passed on to the job
SIDECARS=1                        # the template has a native sidecar (Kubernetes >= 1.29)
GPU_MIN_COMPUTE=6                 # what the job needs from a GPU: Ollama runs 3B models on Pascal or newer (and checks it)
GPU_MIN_GB=10                     # and 10 GB holds the chat, judge and embedding models together

source nautilus/nrp.sh
nrp_main "$@"
