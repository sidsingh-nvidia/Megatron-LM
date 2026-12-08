#!/bin/bash
#SBATCH -t 4:00:00
#SBATCH -N 1
# GPU partitions reject GPU-less jobs; taking all 4 also keeps the node (and its CPUs) to ourselves.
#SBATCH --gres=gpu:4
# CPUs for the clients' processes (the SWE ramp runs up to ~20 agent processes on the host).
#SBATCH --cpus-per-task=32
#
# Run a client from its own node against a server started by launch_minf.sh or launch_vllm.sh (without BENCH), so the
# client does not share CPUs with rank 0's engine, frontend and coordinator. CLIENT=steady (the
# default) runs steady_client.py: BENCH concurrency levels of closed-loop math-blend load,
# throughput from the server's /metrics and interactivity per finished request. CLIENT=smoke runs
# the client.py GSM8K sweep (fixed BENCH_OSL with ignore_eos).
# Waits for the server, writes bench.log / bench.json into the server's experiment directory,
# then touches <exp dir>/done and scancels the server job. (A client colocated in the server job
# only touches done; the server job's watcher then stops it.)
#
# Run from the Megatron-LM repo root:
#   source inference-bench/cluster.env
#   SERVER_JOB=$(sbatch --parsable -q short -t 2:00:00 -N 16 --export=ALL,EXP_NAME=decode,MODEL=ultrav3,... inference-bench/server/launch_minf.sh)
#   sbatch --dependency=after:${SERVER_JOB} --export=ALL,SERVER_JOB=${SERVER_JOB},BENCH="1 2 4 8" inference-bench/server/client.sh
#
# Knobs: SERVER_JOB (required: the launch_minf.sh / launch_vllm.sh job id), CLIENT (steady | smoke |
# sanity, the greedy checkable-answer prompts of sanity.py | inferencex, random-token prompts at
# fixed IX_ISL / IX_OSL with IX_RANGE_RATIO and IX_PROMPTS_PER_CONC, see inferencex_client.py;
# swe_ramp, the OpenSandbox SWE-agent ramp of ramp_agents.sh at BENCH agent counts for
# RAMP_DURATION each; default steady),
# STEADY_WINDOWS (consecutive windows per level, one record each; default 1),
# STEADY_IGNORE_EOS (1 = ignore EOS; with MAX_GEN_TOKENS every request has exactly that OSL),
# STEADY_SAMPLE_INTERVAL (seconds between per-engine gauge samples into steady.engines.jsonl; 0 = off),
# STEADY_PROCS (client processes sharing the in-flight requests; default 1), STEADY_ASYNCIO (1 = the
# in-flight requests as asyncio tasks on one aiohttp session, as vllm bench serve does; default 0),
# STEADY_PROFILE_LEVEL / STEADY_PROFILE_AFTER / STEADY_PROFILE_WINDOW (with PROFILE=1: profile
# that steady level, the last one, for WINDOW s starting AFTER s past its warmup; default -, 120, 5),
# STEADY_NONCE (1 = a random nonce in front of every prompt: no prefix-cache hits; default 0),
# STEADY_DATASET (steady prompts: math | wildchat; default math), STEADY_STREAM_INTERVAL (with
# STEADY_STREAM=1: tokens per streamed chunk after the first; default 1), STEADY_STREAM (1 = stream
# responses, which also records TTFT; default 0),
# STEADY_WARMUP / STEADY_WINDOW (seconds per level; default 60 / 300), MAX_GEN_TOKENS (steady
# output cap; default 0 = none), KEEP_SERVER (1 = leave the server running
# after the sweep; default 0), PROFILE (1 = bracket the first batch size's timed iterations with
# /start_profile + /stop_profile; the server must also run with PROFILE=1) and the BENCH_* knobs of
# launch_minf.sh (BENCH, BENCH_DATASET,
# BENCH_MIN_ISL, BENCH_ISL, BENCH_EXACT_ISLS, BENCH_OSL, BENCH_ITERS, BENCH_WARMUP).

SCRIPT=inference-bench/server/client.sh

if [ -z "${INFERENCE_BENCH_INNER:-}" ]; then
    cd "${SLURM_SUBMIT_DIR:-$PWD}"
    source "${INFERENCE_BENCH_CONFIG:-inference-bench/cluster.env}"
    : "${SERVER_JOB:?set SERVER_JOB to the launch_minf.sh / launch_vllm.sh job id}" "${BENCH:?set BENCH, e.g. \"1 16 64\"}"
    # CLIENT=swe_ramp: SWE-agent load (server/ramp_agents.sh, mini-swe-agent on OpenSandbox), one
    # level per BENCH agent count for RAMP_DURATION each. Runs on the host, not in the container:
    # the harness lives in its own venv (RAMP_HARNESS, RAMP_PYTHON). Needs OPENSANDBOX_API_KEY in
    # (or OPEN_SANDBOX_API_KEY) in the submitting shell (run.sh exports it). Output: <exp dir>/ramp/w<N>/.
    if [ "${CLIENT:-}" == "swe_ramp" ]; then
        export OPENSANDBOX_API_KEY=${OPENSANDBOX_API_KEY:-${OPEN_SANDBOX_API_KEY:-}}
        : "${OPENSANDBOX_API_KEY:?CLIENT=swe_ramp needs OPENSANDBOX_API_KEY (or OPEN_SANDBOX_API_KEY) in the submitting shell}"
        EXP_DIR=
        until [ -n "${EXP_DIR}" ]; do
            EXP_DIR=$(dirname "$(grep -lx "SLURM_JOB_ID=${SERVER_JOB}" inference-bench/experiments/*/config.env 2>/dev/null | head -1)" 2>/dev/null)
            [ "${EXP_DIR}" == "." ] && EXP_DIR=
            [ -z "${EXP_DIR}" ] && sleep 30
        done
        until [ -s "${EXP_DIR}/host" ]; do
            [ -f "${EXP_DIR}/done" ] && { echo "Server exited before becoming ready; see ${EXP_DIR}"; exit 1; }
            sleep 30
        done
        # vLLM only serves its model's name; the mcore server takes any.
        MODEL=openai/model
        grep -q "^FRAMEWORK=vllm" "${EXP_DIR}/config.env" && \
            MODEL=openai/$(sed -n 's/^TOKENIZER=//p' "${EXP_DIR}/config.env")
        echo "CLIENT_JOB=${SLURM_JOB_ID} CLIENT_HOST=$(hostname) CLIENT=swe_ramp LEVELS=${BENCH} RAMP_DURATION=${RAMP_DURATION:-5m} RAMP_MODEL=${MODEL}" >> "${EXP_DIR}/config.env"
        SERVER="$(cat "${EXP_DIR}/host"):5000" MODEL="${MODEL}" LEVELS="${BENCH}" \
            DURATION="${RAMP_DURATION:-5m}" OUT="${PWD}/${EXP_DIR}/ramp" WANDB_MODE=disabled \
            OPENSANDBOX_DOMAIN="${OPENSANDBOX_DOMAIN:-https://k8s-opensand-opensand-6b4cff3a21-1bdfa951f626dc97.elb.us-east-2.amazonaws.com}" \
            OPENSANDBOX_INSECURE_SKIP_TLS_VERIFY=true \
            ${RAMP_HARNESS:+HARNESS="${RAMP_HARNESS}"} ${RAMP_PYTHON:+PYTHON="${RAMP_PYTHON}"} \
            bash inference-bench/server/ramp_agents.sh 2>&1 | tee "${EXP_DIR}/bench.log"
        status=${PIPESTATUS[0]}
        touch "${EXP_DIR}/done"
        [ "${KEEP_SERVER:-0}" != "1" ] && scancel --signal=TERM "${SERVER_JOB}"
        exit ${status}
    fi
    export INFERENCE_BENCH_INNER=1
    # Private copy, as in launch_minf.sh.
    COPY="inference-bench/experiments/.client_${SLURM_JOB_ID:-$$}.sh"
    mkdir -p inference-bench/experiments && cp "${SCRIPT}" "${COPY}"
    srun -N 1 -n 1 \
        --container-image "${INFERENCE_BENCH_SERVE_IMAGE:?set in cluster.env}" \
        --container-mounts "${INFERENCE_BENCH_MOUNTS:?set in cluster.env}" \
        --container-workdir="${PWD}" bash "${COPY}"
    status=$?
    rm -f "${COPY}"
    # Stop the server job: SIGTERM every rank (scancel --signal signals the tasks without
    # cancelling the job), whose EXIT trap stops its server and copies its log; the job then ends
    # normally. Not under PROFILE, where the server must finish writing its traces: a profiled
    # Megatron server exits on its own, and vLLM nodes stop themselves on <exp dir>/done.
    if [ "${KEEP_SERVER:-0}" != "1" ] && [ "${PROFILE:-0}" != "1" ]; then
        scancel --signal=TERM "${SERVER_JOB}"
    fi
    exit ${status}
fi

# Find the server's experiment directory (rank 0 writes config.env at startup). A client colocated
# in the server job (COLOCATE_CLIENT=1) is handed it as CLIENT_EXP_DIR instead: the directory exists
# before any rank starts, so a server that dies at startup is seen through its done file.
EXP_DIR=${CLIENT_EXP_DIR:-}
until [ -n "${EXP_DIR}" ]; do
    EXP_DIR=$(dirname "$(grep -lx "SLURM_JOB_ID=${SERVER_JOB}" inference-bench/experiments/*/config.env 2>/dev/null | head -1)" 2>/dev/null)
    [ "${EXP_DIR}" == "." ] && EXP_DIR=
    [ -z "${EXP_DIR}" ] && sleep 10
done
echo "Server experiment directory: ${EXP_DIR}"

# The launcher writes <exp dir>/host once the HTTP server is up; done means it already exited.
until [ -s "${EXP_DIR}/host" ]; do
    if [ -f "${EXP_DIR}/done" ]; then
        echo "Server exited before becoming ready; see the server logs in ${EXP_DIR}"
        exit 1
    fi
    sleep 10
done
SERVER_HOST=$(cat "${EXP_DIR}/host")
# Make sure the name resolves before the first request (which would otherwise end the run).
for _ in $(seq 60); do getent hosts "${SERVER_HOST}" > /dev/null && break; sleep 5; done
getent hosts "${SERVER_HOST}" > /dev/null || { echo "server host '${SERVER_HOST}' does not resolve"; exit 1; }
SERVER="http://${SERVER_HOST}:5000"
TOKENIZER=$(sed -n 's/^TOKENIZER=//p' "${EXP_DIR}/config.env")
echo "Client on $(hostname), server ${SERVER}"
cat >> "${EXP_DIR}/config.env" <<EOF
CLIENT_JOB=${SLURM_JOB_ID} CLIENT_HOST=$(hostname)
BENCH=${BENCH} BENCH_DATASET=${BENCH_DATASET:-gsm8k} BENCH_MIN_ISL=${BENCH_MIN_ISL:-0} BENCH_ISL=${BENCH_ISL:-0} BENCH_EXACT_ISLS=${BENCH_EXACT_ISLS:-} BENCH_SWE_TRAJS=${BENCH_SWE_TRAJS:-}
BENCH_OSL=${BENCH_OSL:-1024} BENCH_ITERS=${BENCH_ITERS:-3} BENCH_WARMUP=${BENCH_WARMUP:-1}
EOF

# One thread per in-flight request.
ulimit -u unlimited 2>/dev/null
if [ "${CLIENT:-steady}" == "sanity" ]; then
    # Greedy prompts with checkable answers, alone and in a concurrent batch.
    python3 -u inference-bench/server/sanity.py --server "${SERVER}" 2>&1 | tee "${EXP_DIR}/bench.log"
    status=${PIPESTATUS[0]}
elif [ "${CLIENT:-steady}" == "prefix_probe" ]; then
    # vLLM P/D (launch_vllm.sh PD=1, multi-node): multi-turn conversations, one request at a
    # time; does the router keep each conversation on the prefill instance that caches it?
    python3 -u inference-bench/server/prefix_probe.py --server "${SERVER}" --exp-dir "${EXP_DIR}" \
        --out "${EXP_DIR}/prefix_probe.jsonl" 2>&1 | tee "${EXP_DIR}/bench.log"
    status=${PIPESTATUS[0]}
elif [ "${CLIENT:-steady}" == "inferencex" ]; then
    # InferenceX-style random-token load: BENCH concurrency levels, IX_PROMPTS_PER_CONC x c
    # requests each at fixed IX_ISL / IX_OSL (lengths in [IX_RANGE_RATIO x len, len]), ignore_eos.
    echo "CLIENT=inferencex IX_ISL=${IX_ISL:-1024} IX_OSL=${IX_OSL:-1024} IX_RANGE_RATIO=${IX_RANGE_RATIO:-0.8} IX_PROMPTS_PER_CONC=${IX_PROMPTS_PER_CONC:-10}" >> "${EXP_DIR}/config.env"
    python3 -u inference-bench/server/inferencex_client.py \
        --server "${SERVER}" \
        --tokenizer "${TOKENIZER}" \
        --isl "${IX_ISL:-1024}" --osl "${IX_OSL:-1024}" \
        --range-ratio "${IX_RANGE_RATIO:-0.8}" \
        --prompts-per-conc "${IX_PROMPTS_PER_CONC:-10}" \
        --concurrency ${BENCH} \
        --out "${EXP_DIR}/inferencex.jsonl" \
        2>&1 | tee "${EXP_DIR}/bench.log"
    status=${PIPESTATUS[0]}
elif [ "${CLIENT:-steady}" == "steady" ]; then
    echo "CLIENT=steady STEADY_DATASET=${STEADY_DATASET:-math} STEADY_STREAM=${STEADY_STREAM:-0} STEADY_STREAM_INTERVAL=${STEADY_STREAM_INTERVAL:-1} STEADY_IGNORE_EOS=${STEADY_IGNORE_EOS:-0} STEADY_WINDOWS=${STEADY_WINDOWS:-1} STEADY_SAMPLE_INTERVAL=${STEADY_SAMPLE_INTERVAL:-0} STEADY_WARMUP=${STEADY_WARMUP:-60} STEADY_WINDOW=${STEADY_WINDOW:-300} STEADY_NONCE=${STEADY_NONCE:-0} MAX_GEN_TOKENS=${MAX_GEN_TOKENS:-0}" >> "${EXP_DIR}/config.env"
    python3 -u inference-bench/server/steady_client.py \
        --server "${SERVER}" \
        --concurrency ${BENCH} \
        --warmup "${STEADY_WARMUP:-60}" \
        --window "${STEADY_WINDOW:-300}" \
        --max-tokens "${MAX_GEN_TOKENS:-0}" \
        --dataset "${STEADY_DATASET:-math}" \
        $([ "${STEADY_NONCE:-0}" == "1" ] && echo --nonce-prefix) \
        --windows "${STEADY_WINDOWS:-1}" \
        --sample-interval "${STEADY_SAMPLE_INTERVAL:-0}" \
        --procs "${STEADY_PROCS:-1}" \
        $([ "${STEADY_ASYNCIO:-0}" == "1" ] && echo --asyncio) \
        $([ "${STEADY_STREAM:-0}" == "1" ] && echo --stream --stream-interval "${STEADY_STREAM_INTERVAL:-1}") \
        $([ "${STEADY_IGNORE_EOS:-0}" == "1" ] && echo --ignore-eos) \
        $([ "${PROFILE:-0}" == "1" ] && echo --profile-level "${STEADY_PROFILE_LEVEL:-0}" --profile-after "${STEADY_PROFILE_AFTER:-120}" --profile-window "${STEADY_PROFILE_WINDOW:-5}") \
        --out "${EXP_DIR}/steady.jsonl" \
        2>&1 | tee "${EXP_DIR}/bench.log"
    status=${PIPESTATUS[0]}
else
    python3 -u inference-bench/server/client.py \
        --server "${SERVER}" \
        --batch-sizes ${BENCH} \
        --dataset "${BENCH_DATASET:-gsm8k}" \
        $([ -n "${BENCH_SWE_TRAJS:-}" ] && echo --swe-trajs "${BENCH_SWE_TRAJS}") \
        --min-isl "${BENCH_MIN_ISL:-0}" \
        --isl "${BENCH_ISL:-0}" \
        --exact-isls ${BENCH_EXACT_ISLS:-} --tokenizer "${TOKENIZER}" \
        --osl "${BENCH_OSL:-1024}" \
        --iters "${BENCH_ITERS:-3}" \
        --warmup "${BENCH_WARMUP:-1}" \
        --out "${EXP_DIR}/bench.json" \
        --pause "${BENCH_PAUSE:-0}" \
        $([ "${PROFILE:-0}" == "1" ] && { [ "${PROFILE_ALL:-0}" == "1" ] && echo --profile-all || echo --profile; }) \
        $([ "${PROFILE:-0}" == "1" ] && ls "${EXP_DIR}"/pd_hosts/*_0 > /dev/null 2>&1 && \
            echo --profile-servers $(for f in "${EXP_DIR}"/pd_hosts/*_0; do echo "http://$(cat "$f"):8000"; done)) \
        2>&1 | tee "${EXP_DIR}/bench.log"
    status=${PIPESTATUS[0]}
fi
[ "${KEEP_SERVER:-0}" == "1" ] || touch "${EXP_DIR}/done"
exit ${status}
