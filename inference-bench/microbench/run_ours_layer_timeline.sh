#!/bin/bash
# ours_layer_timeline.py on every GPU of a one-node job (one task per GPU). ARGS, OUT_TAG.
cd "$(dirname "$(readlink -f "$0")")/../.."  # repo root
export RANK=${SLURM_PROCID} LOCAL_RANK=${SLURM_LOCALID} WORLD_SIZE=${SLURM_NTASKS}
export MASTER_ADDR=127.0.0.1 MASTER_PORT=${MASTER_PORT:-29950}
export TRITON_CACHE_DIR=/tmp/triton_cache_ours_${RANK}
export PYTHONPATH=${PWD}${PYTHONPATH:+:${PYTHONPATH}}
OUT=inference-bench/microbench/results/ours_layers_${OUT_TAG:-${SLURM_JOB_ID:-local}}.log
if [ "${RANK}" == "0" ]; then
  python3 -u inference-bench/microbench/ours_layer_timeline.py ${ARGS:-} --out ${OUT} 2>&1 | grep -v -i "warn\|pynvml\|symm_mem.enable"
else
  python3 -u inference-bench/microbench/ours_layer_timeline.py ${ARGS:-} > /tmp/ours_layers_rank${RANK}.log 2>&1 || tail -30 /tmp/ours_layers_rank${RANK}.log
fi
