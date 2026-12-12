#!/bin/bash
# flashinfer_anatomy.py on every GPU of a one-node job, inside the vLLM image (FlashInfer as vLLM
# ships it). ARGS, OUT_TAG.
cd "$(dirname "$(readlink -f "$0")")/../.."  # repo root
export RANK=${SLURM_PROCID} LOCAL_RANK=${SLURM_LOCALID} WORLD_SIZE=${SLURM_NTASKS}
export MASTER_ADDR=127.0.0.1 MASTER_PORT=${MASTER_PORT:-29980}
export FLASHINFER_WORKSPACE_BASE=/tmp/fi_ws_${RANK}
mkdir -p inference-bench/microbench/results
LOG=inference-bench/microbench/results/fi_anatomy_${OUT_TAG:-${SLURM_JOB_ID:-local}}.log
CSV=inference-bench/microbench/results/fi_anatomy_${OUT_TAG:-${SLURM_JOB_ID:-local}}.csv
if [ "${RANK}" == "0" ]; then
  python3 -u inference-bench/microbench/flashinfer_anatomy.py ${ARGS:-} --csv ${CSV} 2>&1 | grep -v -i "warn\|pynvml" | tee -a ${LOG}
else
  python3 -u inference-bench/microbench/flashinfer_anatomy.py ${ARGS:-} > /tmp/fi_rank${RANK}.log 2>&1 || tail -30 /tmp/fi_rank${RANK}.log
fi
