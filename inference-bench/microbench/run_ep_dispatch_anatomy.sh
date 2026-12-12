#!/bin/bash
# ep_dispatch_anatomy.py on every GPU of a one-node job (one EP group), over a matrix of runs.
# Run as one task per GPU (srun / broker job with ntasks-per-node = GPUs); every task walks the
# same matrix, so each python invocation is one collective program.
#   RUNS: ';'-separated argument lists (default below); OUT_TAG: results file tag.
# Output (rank 0): inference-bench/microbench/results/ep_anatomy_<tag>.{log,csv}
cd "$(dirname "$(readlink -f "$0")")/../.."  # repo root
export RANK=${SLURM_PROCID} LOCAL_RANK=${SLURM_LOCALID} WORLD_SIZE=${SLURM_NTASKS}
export MASTER_ADDR=127.0.0.1
export TRITON_CACHE_DIR=/tmp/triton_cache_${RANK}
export PYTHONPATH=${PWD}${PYTHONPATH:+:${PYTHONPATH}}
TAG=${OUT_TAG:-${SLURM_JOB_ID:-local}}
mkdir -p inference-bench/microbench/results
LOG=inference-bench/microbench/results/ep_anatomy_${TAG}.log
CSV=inference-bench/microbench/results/ep_anatomy_${TAG}.csv
RUNS=${RUNS:-"--backend agv;--backend a2a;--backend deepep"}
port=29700
IFS=';' read -ra R <<< "${RUNS}"
for args in "${R[@]}"; do
  export MASTER_PORT=$((port++))
  PRE=()
  if [ -n "${NSYS:-}" ]; then
    # NSYS=1: profile every rank, one report per run and rank (graph nodes traced individually).
    name=$(echo "${args}" | tr -c 'a-zA-Z0-9\n' '_' | tr -s '_')
    PRE=(nsys profile -t cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none -f true
         -o inference-bench/microbench/results/nsys_${TAG}_${name}_rank${RANK})
  fi
  if [ "${RANK}" == "0" ]; then
    "${PRE[@]}" python3 -u inference-bench/microbench/ep_dispatch_anatomy.py ${args} ${EXTRA_ARGS:-} --csv ${CSV} 2>&1 \
      | grep -v -i "warn\|pynvml" | tee -a ${LOG}
  else
    "${PRE[@]}" python3 -u inference-bench/microbench/ep_dispatch_anatomy.py ${args} ${EXTRA_ARGS:-} > /tmp/anatomy_rank${RANK}.log 2>&1 \
      || tail -20 /tmp/anatomy_rank${RANK}.log
  fi
done
