#!/bin/bash
#SBATCH --job-name=swebench-live-osb
#SBATCH --account=nemotron_sw_pre
#SBATCH --partition=cpu
#SBATCH --qos=cpu-normal
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
#
# Live SWE-bench load on OpenSandbox: WORKERS agents for DURATION, spread over PROCS
# processes on this CPU node. Agents and metrics run here; task commands run in
# OpenSandbox sandboxes (one per active agent).
#
# Required at submit time:
#   SERVER                 host:port of the inference server
#   OPENSANDBOX_DOMAIN     https://<opensandbox-host>
#   OPENSANDBOX_API_KEY    (or OPEN_SANDBOX_API_KEY)
#
#   sbatch --export=ALL,SERVER=10.x.x.x:5000,WORKERS=100,DURATION=10m bench_live_opensandbox.sbatch
#
# Optional (env vars):
#   MODEL           litellm model name (default: openai/model)
#   WORKERS         concurrent agents (default: 100)
#   PROCS           client processes (default: ceil(WORKERS / 10)); keep <= --cpus-per-task
#   DURATION        run length, e.g. 600, 10m, 2h (default: 10m)
#   BUCKET          bucket width in seconds (default: 60)
#   SLICE           task slice, e.g. 0:100 (default: all 500)
#   STEP_LIMIT      max agent steps per task (default: 100)
#   STREAM          set to 0 to disable streaming (default: 1)
#   WANDB_RUN_NAME  wandb run name; wandb runs offline if no WANDB_API_KEY is found
#   OPENSANDBOX_INSECURE_SKIP_TLS_VERIFY  true for self-signed certs
set -euo pipefail

ROOT="${ROOT:-$(dirname "$(realpath "$0")")}"
if [ -n "${SLURM_JOB_ID:-}" ] && [ -f "$SLURM_SUBMIT_DIR/bench_live_opensandbox.py" ]; then
    ROOT="$SLURM_SUBMIT_DIR"   # sbatch runs a copy of this script from a spool dir
fi
# The harness venv (requirements.txt): $ROOT/.venv if present, else the shared one.
if [ -z "${PYTHON:-}" ]; then
    PYTHON=$ROOT/.venv/bin/python
    [ -x "$PYTHON" ] || PYTHON=/home/sidsingh/opensandbox/.venv/bin/python
fi
RUNS="${RUNS:-$ROOT/runs}"

SERVER="${SERVER:?pass SERVER=<ip>:<port>}"
export OPENSANDBOX_DOMAIN="${OPENSANDBOX_DOMAIN:?pass OPENSANDBOX_DOMAIN=https://<host>}"
export OPENSANDBOX_API_KEY="${OPENSANDBOX_API_KEY:-${OPEN_SANDBOX_API_KEY:?set OPENSANDBOX_API_KEY}}"
export OPENAI_API_BASE="http://${SERVER}/v1"
export OPENAI_API_KEY="${OPENAI_API_KEY:-dummy}"
export MSWEA_COST_TRACKING=ignore_errors

if [ -f "$HOME/.wandb_credentials" ]; then
    source "$HOME/.wandb_credentials"
fi
if [ -z "${WANDB_API_KEY:-}" ] && [ -z "${WANDB_MODE:-}" ]; then
    echo "no WANDB_API_KEY; logging wandb offline"
    export WANDB_MODE=offline
fi

MODEL="${MODEL:-openai/model}"
WORKERS="${WORKERS:-100}"
PROCS="${PROCS:-$(( (WORKERS + 9) / 10 ))}"
DURATION="${DURATION:-10m}"
BUCKET="${BUCKET:-60}"
STEP_LIMIT="${STEP_LIMIT:-100}"
STREAM_ARG=$([ "${STREAM:-1}" = "0" ] && echo "--no-stream" || echo "")
SLICE_ARG=${SLICE:+--slice $SLICE}
WANDB_RUN_NAME_ARG=${WANDB_RUN_NAME:+--wandb-run-name $WANDB_RUN_NAME}

OUT="$RUNS/osb_${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"
echo "=== bench_live_opensandbox ==="
echo "server=$OPENAI_API_BASE  model=$MODEL  workers=$WORKERS  procs=$PROCS  duration=$DURATION  bucket=${BUCKET}s  node=$(hostname)"
echo "output=$OUT"

cd "$ROOT"
exec "$PYTHON" bench_live_opensandbox.py \
    --procs "$PROCS" \
    --duration "$DURATION" \
    --bucket "$BUCKET" \
    --model "$MODEL" \
    --subset verified \
    --split test \
    --workers "$WORKERS" \
    -o "$OUT" \
    -c swebench.yaml \
    -c agent.step_limit="$STEP_LIMIT" \
    -c nemotron.yaml \
    $STREAM_ARG $SLICE_ARG $WANDB_RUN_NAME_ARG
