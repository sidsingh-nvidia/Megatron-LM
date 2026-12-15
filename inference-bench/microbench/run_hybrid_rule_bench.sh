#!/bin/bash
# hybrid_rule_bench.py on every GPU of the job (one task per GPU; multi-node: one EP group over
# all nodes, which needs one NVLink domain: submit with --segment = nodes).
#   RUNS: ';'-separated argument lists; OUT_TAG: results tag.
cd "$(dirname "$(readlink -f "$0")")/../.."  # repo root
export RANK=${SLURM_PROCID} LOCAL_RANK=${SLURM_LOCALID} WORLD_SIZE=${SLURM_NTASKS}
export MASTER_ADDR=$(python3 - <<'PY'
import os, re
m = re.match(r"([^,\[]+)(?:\[([^\]]+)\])?", os.environ.get("SLURM_JOB_NODELIST", "localhost"))
print(m.group(1) + (m.group(2).split(",")[0].split("-")[0] if m.group(2) else ""))
PY
)
export TRITON_CACHE_DIR=/tmp/triton_cache_hyb_${RANK}
export PYTHONPATH=${PWD}${PYTHONPATH:+:${PYTHONPATH}}
mkdir -p inference-bench/microbench/results
TAG=${OUT_TAG:-${SLURM_JOB_ID:-local}}
LOG=inference-bench/microbench/results/hybrid_rules_${TAG}.log
CSV=inference-bench/microbench/results/hybrid_rules_${TAG}.csv
port=29870
IFS=';' read -ra R <<< "${RUNS:---pattern lopsided}"
for args in "${R[@]}"; do
  export MASTER_PORT=$((port++))
  if [ "${RANK}" == "0" ]; then
    python3 -u inference-bench/microbench/hybrid_rule_bench.py ${args} --csv ${CSV} 2>&1 | grep -v -i "warn\|pynvml\|symm_mem.enable" | tee -a ${LOG}
  else
    python3 -u inference-bench/microbench/hybrid_rule_bench.py ${args} > /tmp/hyb_rank${RANK}.log 2>&1 || tail -20 /tmp/hyb_rank${RANK}.log
  fi
done
