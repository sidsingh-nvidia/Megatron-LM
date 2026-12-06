#!/bin/bash
# Submit a server (server/launch_minf.sh, or server/launch_vllm.sh with FRAMEWORK=vllm) and its
# client sweep (server/client.sh) from a run config.
#
# Run from the Megatron-LM repo root:
#   inference-bench/run.sh inference-bench/configs/agg/ultrav3_wide_ep.env
#   inference-bench/run.sh inference-bench/configs/agg/superv3_narrow_ep.env GEMM_BACKEND=vllm BENCH="4 8"
#
# A config is a KEY=value file of launcher / client.sh knobs plus:
#   FRAMEWORK minf (Megatron Core dynamic inference) | vllm   (default: minf)
#   NODES  server nodes; multi-node servers also get --segment SEGMENT, keeping each SEGMENT
#          nodes in one NVLink domain for the NVLS / symmetric-memory dispatch
#   SEGMENT nodes that must share an NVLink domain (default: NODES; lower it when the NVLink
#          groups are smaller than the job, e.g. narrow EP, for faster scheduling)
#   QOS    server QoS                                  (default: SBATCH_QOS from cluster.env)
#   TIME   time limit of both jobs                     (default: 2:00:00)
#   COLOCATE_CLIENT 1 = run the client inside the server job, on its last node, instead of
#          a separate 1-node client job (FRAMEWORK=minf)   (default: 0)
#   PD     1 = prefill/decode disaggregation (FRAMEWORK=minf only): one server job of
#          PREFILL_NODES (default 1) prefill-pool nodes plus NODES decode-pool nodes, the
#          decode pool hosting the frontend. Any PREFILL_<KNOB> overrides <KNOB> for the
#          prefill pool only (PREFILL_TP, PREFILL_EP, PREFILL_CUDA_GRAPH_MAX_TOKENS, ...).
#          SEGMENT defaults to all the job's nodes, keeping both pools in one NVLink domain.
#   AFTER  job id this run's server waits for (afterany), to chain runs under a per-user job cap
# KEY=VALUE arguments after the config override it. EXP_NAME defaults to the config's name
# (with _vllm appended for FRAMEWORK=vllm).
# The client starts with the server (--dependency=after) and waits for it to come up; when
# the sweep ends it shuts the server down. Results land in the server's experiment directory.

set -euo pipefail
CONFIG=${1:?usage: inference-bench/run.sh <config> [KEY=VALUE ...]}
shift
source "${INFERENCE_BENCH_CONFIG:-inference-bench/cluster.env}"
set -a
source "${CONFIG}"
for kv in "$@"; do export "${kv}"; done
SUFFIX=; [ "${FRAMEWORK:-minf}" == "vllm" ] && SUFFIX=_vllm
EXP_NAME=${EXP_NAME:-$(basename "${CONFIG}" .env)${SUFFIX}}
set +a
: "${NODES:?set NODES in ${CONFIG}}" "${BENCH:?set BENCH in ${CONFIG}}"

# PD=1: one job holds both pools, the PREFILL_NODES prefill nodes first, then the NODES decode nodes
# (launch_minf.sh and launch_vllm.sh alike). With PREFILL_GPUS the pools split one node's GPUs
# instead, and the job is the config's NODES.
JOB_NODES=${NODES}
if [ "${PD:-0}" == "1" ] && [ -z "${PREFILL_GPUS:-}" ]; then
    export PREFILL_NODES=${PREFILL_NODES:-1}
    JOB_NODES=$((NODES + PREFILL_NODES))
fi
SERVER_OPTS=(-N "${JOB_NODES}" -t "${TIME:-2:00:00}")
[ "${JOB_NODES}" -gt 1 ] && SERVER_OPTS+=(--segment "${SEGMENT:-${JOB_NODES}}")
[ -n "${QOS:-}" ] && SERVER_OPTS+=(-q "${QOS}")
[ -n "${AFTER:-}" ] && SERVER_OPTS+=(--dependency=afterany:"${AFTER}")

# COLOCATE_CLIENT=1 (FRAMEWORK=minf): no client job; the server job runs client.sh on its last
# node (see launch_minf.sh), so the run needs no extra node.
if [ "${COLOCATE_CLIENT:-0}" == "1" ]; then
    [ "${FRAMEWORK:-minf}" == "minf" ] || { echo "COLOCATE_CLIENT=1 needs FRAMEWORK=minf"; exit 1; }
    SERVER_JOB=$(CLIENT_BENCH="${BENCH}" env -u BENCH sbatch --parsable "${SERVER_OPTS[@]}" \
        --export=ALL inference-bench/server/launch_minf.sh)
    echo "${EXP_NAME}: server ${SERVER_JOB} (${JOB_NODES} nodes), client colocated"
    exit 0
fi
# Without BENCH the server only serves; the sweep runs from the client's own node.
SERVER_JOB=$(env -u BENCH sbatch --parsable "${SERVER_OPTS[@]}" --export=ALL \
    inference-bench/server/launch_${FRAMEWORK:-minf}.sh)
CLIENT_JOB=$(sbatch --parsable -t "${TIME:-2:00:00}" --dependency=after:"${SERVER_JOB}" \
    --export=ALL,SERVER_JOB="${SERVER_JOB}" inference-bench/server/client.sh)
echo "${EXP_NAME}: server ${SERVER_JOB} (${JOB_NODES} nodes), client ${CLIENT_JOB}"
