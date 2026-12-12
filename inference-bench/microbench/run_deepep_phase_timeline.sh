#!/bin/bash
# deepep_phase_timeline.py on every GPU of a one-node job (one task per GPU).
# ARGS: extra arguments; OUT_TAG: results file tag.
cd "$(dirname "$(readlink -f "$0")")/../.."  # repo root
export RANK=${SLURM_PROCID} LOCAL_RANK=${SLURM_LOCALID} WORLD_SIZE=${SLURM_NTASKS}
export MASTER_ADDR=127.0.0.1 MASTER_PORT=${MASTER_PORT:-29800}
export PYTHONPATH=${PWD}${PYTHONPATH:+:${PYTHONPATH}}
OUT=inference-bench/microbench/results/deepep_phases_${OUT_TAG:-${SLURM_JOB_ID:-local}}.log
if [ "${RANK}" == "0" ]; then
  python3 -u inference-bench/microbench/deepep_phase_timeline.py ${ARGS:-} --out ${OUT} 2>&1 | grep -v -i "warn\|pynvml"
else
  python3 -u inference-bench/microbench/deepep_phase_timeline.py ${ARGS:-} > /tmp/phases_rank${RANK}.log 2>&1 || tail -30 /tmp/phases_rank${RANK}.log
fi
