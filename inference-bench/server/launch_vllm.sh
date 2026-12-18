#!/bin/bash
#SBATCH -t 4:00:00
#SBATCH -N 1
#SBATCH --gres=gpu:4
#
# Serve Nemotron nano-3.5, Super v3 or Ultra v3 with vLLM (4 GPUs per node), as the vLLM
# counterpart of launch_minf.sh: same experiment directory, same port (5000), and the same
# handshake with client.sh (config.env, then <exp dir>/host when ready; the client's scancel stops it).
#
# One vLLM engine spans the whole job: TP within each data-parallel rank, DP over the rest of the
# GPUs, and --enable-expert-parallel, so the experts are sharded over all of them (EP = all GPUs).
# Node 0 runs the API server; the other nodes join it headless. Multi-node jobs need
# `--segment <N>` with `-N <N>` to stay in one NVLink domain (run.sh passes it).
#
# Run from the Megatron-LM repo root (or through run.sh with FRAMEWORK=vllm):
#   source inference-bench/cluster.env
#   sbatch -N 2 --segment 2 --export=ALL,EXP_NAME=vllm,MODEL=superv3 inference-bench/server/launch_vllm.sh
#
# Knobs (environment variables):
#   MODEL           nanov3p5 | superv3 | ultrav3 | dsv41flash          (default: nanov3p5)
#                   dsv41flash: DeepSeek-V4.1-Flash (DSV41_MODEL overrides), its own FP8 checkpoint (MXFP8 linears, MXFP4
#                   experts); the router's hybrid cache layout (PD=1) is Nemotron-only, so it is skipped
#   TP              tensor parallel size per DP rank; > 4 spans nodes   (default: 4; ultrav3, dsv41flash: 8)
#   PREFIX_CACHING  1 = vLLM prefix caching                            (default: 1)
#   FP8_RECIPE      mxfp8 = quantize the BF16 checkpoint to MXFP8 at load (--quantization mxfp8),
#                   as FP8_RECIPE=mxfp8 does for launch_minf.sh; unset = BF16  (default: unset)
#   EXTRA_ARGS      extra `vllm serve` flags, e.g. "--max-num-seqs 512"; later flags win, so
#                   "--all2all-backend allgather_reducescatter" restores vLLM's default EP dispatch
#   NVLINK_AGRS     1 = EP dispatch / combine with MInf's NVLink-multicast all-gather-v /
#                   reduce-scatter-v (vLLM backend nvlink_allgather_reducescatter, loaded as a plugin
#                   from NVLINK_AGRS_PLUGIN over allgather_reducescatter); needs DP > 1  (default: 0)
#   NVLINK_AGRS_PLUGIN  plugin directory (default: inference-bench/server/vllm_nvlink_agrs_plugin)
#   SP_SHARED_TP    1 = keep the Nemotron-H shared expert TP-sharded under sequence-parallel MoE
#                   (EP with TP > 1 and DP > 1) instead of replicated, via the vLLM general plugin
#                   in SP_SHARED_TP_PLUGIN (default: inference-bench/server/vllm_sp_shared_tp_plugin)
#                   (default: 0)
#   PROFILE         1 = run vllm serve under nsys (installed from NVIDIA's devtools apt repo if the
#                   image has none) with vLLM's CUDA profiler, as in vLLM's profiling guide:
#                   capture range = cudaProfilerApi, driven by the client's /start_profile and
#                   /stop_profile (CLIENT=smoke PROFILE=1). Traces: <exp dir>/trace_node<N>*.nsys-rep
#                   (default: 0)
#   PD              1 = prefill/decode disaggregation on one node: a prefill instance on the first
#                   PREFILL_GPUS GPUs and a decode instance on the rest (TP = their GPU counts),
#                   NixlConnector between them, vllm_pd_proxy.py on port 5000   (default: 0)
#   PREFILL_GPUS    with PD=1: prefill instance GPUs, 1-3                  (default: 2)
#   PD_BLOCK_SIZE   with PD=1: --block-size of both instances              (default: 128)
# Other launch_minf.sh knobs (EP, DISPATCHER, BUFFER_GB, ...) do not apply and are ignored.

SCRIPT=inference-bench/server/launch_vllm.sh

# ── Outer: inside sbatch, launch one task per node in the vLLM container ───────
if [ -z "${INFERENCE_BENCH_INNER:-}" ]; then
    cd "${SLURM_SUBMIT_DIR:-$PWD}"
    source "${INFERENCE_BENCH_CONFIG:-inference-bench/cluster.env}"
    export EXP_DIR="inference-bench/experiments/$(date +%Y%m%d_%H%M%S)_${EXP_NAME:-run}"
    mkdir -p "${EXP_DIR}"
    echo "Experiment directory: ${EXP_DIR}"
    # Nodes run a private copy, as in launch_minf.sh.
    cp "${SCRIPT}" "${EXP_DIR}/launch_vllm.sh"
    export INFERENCE_BENCH_INNER=1
    NUM_NODES=${SLURM_JOB_NUM_NODES:-1}
    srun -l -N "${NUM_NODES}" -n "${NUM_NODES}" --ntasks-per-node 1 --cpus-per-task 144 \
        --container-image "${INFERENCE_BENCH_VLLM_IMAGE:?set in cluster.env}" \
        --container-mounts "${INFERENCE_BENCH_MOUNTS:?set in cluster.env}" \
        --container-workdir="${PWD}" bash "${EXP_DIR}/launch_vllm.sh"
    exit $?
fi

# ── Inner: one node ────────────────────────────────────────────────────────────
NODE_RANK=${SLURM_NODEID:-0}
NUM_NODES=${SLURM_JOB_NUM_NODES:-1}
export VLLM_ENGINE_READY_TIMEOUT_S=3600
# A broken transformers under ~/.local would shadow the container's copy in the API-server workers.
export PYTHONNOUSERSITE=1
# Per-job node-local scratch (cleared after the job) for compile caches, temp files and the live
# log; nothing there is needed once the job ends.
# (In the container $USER is root; SLURM_JOB_USER is the submitting user.)
SCRATCH=${INFERENCE_BENCH_SCRATCH:-/raid/scratch}/${SLURM_JOB_USER:-${USER}}/${SLURM_JOB_ID:-local}
export TMPDIR=${SCRATCH}/tmp_node${NODE_RANK}
mkdir -p "${TMPDIR}"
export TRITON_CACHE_DIR=${SCRATCH}/triton_cache TORCHINDUCTOR_CACHE_DIR=${SCRATCH}/inductor_cache
export VLLM_CACHE_ROOT=${SCRATCH}/vllm_cache
# FlashInfer's JIT builds and downloaded cubins (<base>/.cache/flashinfer; default base is $HOME).
export FLASHINFER_WORKSPACE_BASE=${SCRATCH}/flashinfer
# Unbuffered, so a node stopped by SIGTERM loses none of its log.
export PYTHONUNBUFFERED=1
# PROFILE=1: nsys around vllm serve (vLLM profiling guide). The worker processes must be spawned,
# not forked, for nsys to follow them.
if [ "${PROFILE:-0}" == "1" ]; then
    if ! command -v nsys > /dev/null; then
        echo "PROFILE=1: installing nsight-systems-cli"
        export DEBIAN_FRONTEND=noninteractive
        {
            apt-get update
            apt-get install -y --no-install-recommends gnupg
            echo "deb http://developer.download.nvidia.com/devtools/repos/ubuntu$(source /etc/lsb-release; echo "$DISTRIB_RELEASE" | tr -d .)/$(dpkg --print-architecture) /" \
                > /etc/apt/sources.list.d/nvidia-devtools.list
            apt-key adv --fetch-keys http://developer.download.nvidia.com/compute/cuda/repos/ubuntu1804/x86_64/7fa2af80.pub
            apt-get update
            apt-get install -y nsight-systems-cli
        } > "${EXP_DIR}/nsys_install_node${SLURM_NODEID:-0}.log" 2>&1
        command -v nsys > /dev/null || { echo "PROFILE=1: nsys install failed; see ${EXP_DIR}/nsys_install_node${SLURM_NODEID:-0}.log"; exit 1; }
    fi
    export VLLM_WORKER_MULTIPROC_METHOD=spawn
fi
# NVLINK_AGRS=1: the vLLM general plugin replaces allgather_reducescatter's all2all manager with
# nvlink_allgather_reducescatter (the image's vLLM fixes the --all2all-backend choices at import).
# NVLINK_HYBRID_THRESHOLD=<tokens> (implies NVLINK_AGRS=1): Megatron's nvl_hybrid dispatcher,
# multicast up to that many EP-wide tokens per step, unicast above (Megatron's default: 1024).
# NVLINK_HYBRID_COMBINE_THRESHOLD: the combine's threshold (default: NVLINK_HYBRID_THRESHOLD).
# NVLINK_HYBRID_RULE: global | global_imbalance | local, as launch_minf.sh's HYBRID_RULE (default:
# global); PREFILL_NVLINK_HYBRID_RULE: with PD, the prefill instances' rule (default: the same).
[ -n "${NVLINK_HYBRID_THRESHOLD:-}" ] && NVLINK_AGRS=1 && \
    export VLLM_NVLINK_AGRS_HYBRID_THRESHOLD=${NVLINK_HYBRID_THRESHOLD} \
           VLLM_NVLINK_AGRS_HYBRID_RULE=${NVLINK_HYBRID_RULE:-global}
[ -n "${NVLINK_HYBRID_COMBINE_THRESHOLD:-}" ] && \
    export VLLM_NVLINK_AGRS_HYBRID_COMBINE_THRESHOLD=${NVLINK_HYBRID_COMBINE_THRESHOLD}
if [ "${NVLINK_AGRS:-0}" == "1" ]; then
    NVLINK_AGRS_PLUGIN=${NVLINK_AGRS_PLUGIN:-${PWD}/inference-bench/server/vllm_nvlink_agrs_plugin}
    [ -d "${NVLINK_AGRS_PLUGIN}" ] || { echo "NVLINK_AGRS=1: no plugin at ${NVLINK_AGRS_PLUGIN}"; exit 1; }
    export PYTHONPATH=${NVLINK_AGRS_PLUGIN}${PYTHONPATH:+:${PYTHONPATH}}
    export VLLM_NVLINK_AGRS=1
fi
# SP_SHARED_TP=1: under sequence-parallel MoE (EP with TP > 1 and DP > 1) vLLM replicates the
# Nemotron-H shared expert on every TP rank; this vLLM general plugin keeps it TP-sharded on the
# full token set and folds its reduction into the MoE output's all-reduce.
if [ "${SP_SHARED_TP:-0}" == "1" ]; then
    SP_SHARED_TP_PLUGIN=${SP_SHARED_TP_PLUGIN:-${PWD}/inference-bench/server/vllm_sp_shared_tp_plugin}
    [ -d "${SP_SHARED_TP_PLUGIN}" ] || { echo "SP_SHARED_TP=1: no plugin at ${SP_SHARED_TP_PLUGIN}"; exit 1; }
    export PYTHONPATH=${SP_SHARED_TP_PLUGIN}${PYTHONPATH:+:${PYTHONPATH}}
    export VLLM_SP_SHARED_TP=1
fi
# FlashInfer autotune results (keyed by FlashInfer version, GPU and model / parallel config) persist
# across jobs when cluster.env sets a shared directory; otherwise every job retunes (~10 min).
[ -n "${INFERENCE_BENCH_FI_AUTOTUNE_DIR:-}" ] && export VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR=${INFERENCE_BENCH_FI_AUTOTUNE_DIR}

# vLLM's modular TRT-LLM FP8/MXFP8 experts (used with an EP all2all backend) call FlashInfer's
# trtllm_fp8_block_scale_routed_moe without activation_type, so FlashInfer assumes gated SwiGLU and
# rejects non-gated (squared-ReLU) experts such as Nemotron's: "intermediate_size *
# intermediate_size_factor == Mn (5376 vs. 2688)". Pass the layer's activation, as the monolithic
# path already does. Patches this job's container copy of vLLM only.
if [ "${FP8_RECIPE:-}" == "mxfp8" ]; then
    python3 - <<'EOF' || { echo "vLLM MXFP8 activation patch failed"; exit 1; }
import re
import vllm.model_executor.layers.fused_moe.experts.trtllm_fp8_moe as m

path = m.__file__
src = open(path).read()
call = re.search(r"\n( *)(\w+ = flashinfer\.fused_moe\.trtllm_fp8_block_scale_routed_moe\(\n)", src)
assert call, "routed MoE call not found"
if "activation_type=" in src[call.end():src.index("\n" + call.group(1) + ")", call.end())]:
    print("vLLM MXFP8 activation patch: already passes activation_type")
else:
    indent = call.group(1)
    patched = (
        f"\n{indent}from vllm.model_executor.layers.quantization.utils.flashinfer_utils "
        f"import activation_to_flashinfer_int as _act_to_fi\n"
        f"{indent}{call.group(2)}{indent}    activation_type=_act_to_fi(activation),\n"
    )
    open(path, "w").write(src[:call.start()] + patched + src[call.end():])
    print(f"vLLM MXFP8 activation patch: applied to {path}")
EOF
fi

case "${MODEL:-nanov3p5}" in
    nanov3p5) HF_MODEL=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 ;;
    superv3) HF_MODEL=nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16 ;;
    ultrav3) HF_MODEL=nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16 ;;
    # FP8 checkpoint (MXFP8 linears, MXFP4 experts). vLLM's GB200 PD recipe serves the -1017
    # revision; its benchmarks were measured on an earlier one. Same architecture and format.
    dsv41flash) HF_MODEL=${DSV41_MODEL:-deepseek-ai/DeepSeek-V4.1-Flash} ;;
    *) echo "Unknown MODEL ${MODEL}"; exit 1 ;;
esac

# Ultra v3 runs TP8 (a TP group spans two nodes); the others default to TP4, as in launch_minf.sh.
case "${MODEL:-nanov3p5}" in ultrav3|dsv41flash) TP=${TP:-8} ;; *) TP=${TP:-4} ;; esac
# Nemotron 3 is a hybrid Mamba model with Nemotron's reasoning / tool-call formats; DeepSeek V4.1
# has its own tokenizer (chat encoding), reasoning and tool-call parsers in vLLM.
if [ "${MODEL:-nanov3p5}" == "dsv41flash" ]; then
    NEMOTRON_H=0
    # Text only, as vLLM's verified GB200 runs (the vision encoder is never loaded). Engine
    # settings from InferenceX's GB200 DeepSeek-V4.1-Flash config: compiled forward (vLLM
    # otherwise runs this model uncompiled), FlashInfer sparse-MLA attention with an MXFP4 indexer
    # cache, FP8 KV cache, Engram tables offloaded to CPU memory, the V2 model runner and the Rust
    # frontend. Decode instances (PD=1) override the CUDA graph mode below.
    MODEL_ARGS=(--tokenizer-mode deepseek_v41 --language-model-only
        --compilation-config '{"mode":"VLLM_COMPILE","cudagraph_mode":"FULL_AND_PIECEWISE"}'
        --attention-config '{"backend":"FLASHINFER_MLA_SPARSE_DSV41","indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true}'
        --kernel-config '{"enable_flashinfer_autotune":true,"sparse_indexer_topk_backend":"deep_select"}'
        --kv-cache-dtype fp8
        --engram-config '{"cpu_offload":true,"use_thp":true}')
    # DSV41_SPEC=<n> (default 5; 0 = off): speculative decoding with the checkpoint's own DSpark
    # draft, n tokens per step, standard rejection sampling (real acceptance; InferenceX's config
    # uses synthetic acceptance, which only models the acceptance rate).
    if [ "${DSV41_SPEC:-5}" != "0" ]; then
        MODEL_ARGS+=(--speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":${DSV41_SPEC:-5},\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"standard\"}")
    fi
    # DSV41_RUST_FRONTEND=1 (default 0): InferenceX's Rust frontend. It ignores
    # --enable-auto-tool-choice ("currently has no effect in Rust frontend"), which agents need, and
    # under PD the router's requests to its prefill instance failed with broken pipes.
    export VLLM_DEEP_GEMM_WARMUP=skip VLLM_USE_V2_MODEL_RUNNER=1 VLLM_USE_RUST_FRONTEND=${DSV41_RUST_FRONTEND:-0}
    PARSER_ARGS=(--reasoning-parser deepseek_v41 --enable-auto-tool-choice --tool-call-parser deepseek_v41)
else
    NEMOTRON_H=1
    MODEL_ARGS=()
    PARSER_ARGS=(--reasoning-parser nemotron_v3 --enable-auto-tool-choice --tool-call-parser qwen3_coder)
fi
if (( (4 * NUM_NODES) % TP )); then
    echo "TP=${TP} must divide the job's $((4 * NUM_NODES)) GPUs"
    exit 1
fi
DP=$((4 * NUM_NODES / TP))

ARGS=(
    --model "${HF_MODEL}" --dtype bfloat16 --trust-remote-code --port 5000 "${MODEL_ARGS[@]}"
    --max-model-len 262144
    --tensor-parallel-size "${TP}" --data-parallel-size "${DP}" --enable-expert-parallel
    # The EP dispatch InferenceX's vLLM GB200 recipes use. With one DP rank (EP = TP) vLLM ignores
    # it and skips EP communication (tokens replicated across TP; the TP all-reduce combines).
    --all2all-backend flashinfer_nvlink_one_sided
)
# Decode attention: FlashInfer's planned decode instead of its TRT-LLM-gen decode kernel, which
# vLLM auto-selects on Blackwell. Under KV skew (one long request among short ones, common with
# long reasoning outputs) the TRT-LLM-gen kernel slows down: the whole batch waits for the longest
# context. On Ultra wide EP (BF16) planned decode lowered TPOT p50 by 4 / 6 / 13 % at 4 / 8 / 16
# requests per GPU and raised it by 6 % at 2 per GPU.
# (Nemotron only: DeepSeek V4.1 sets its own sparse-MLA attention config above.)
[ "${NEMOTRON_H}" == "1" ] && ARGS+=(--attention-config.use_trtllm_attention false)
# NVLINK_AGRS=1 runs over allgather_reducescatter, whose manager the plugin replaces.
[ "${NVLINK_AGRS:-0}" == "1" ] && ARGS+=(--all2all-backend allgather_reducescatter)
[ "${PROFILE:-0}" == "1" ] && ARGS+=(--profiler-config.profiler cuda)
# The API server (node 0) splits reasoning from the answer and parses tool calls (Nemotron 3 emits
# Qwen3-Coder-style XML tool calls; launch_minf.sh's qwen3-coder-tool parser). Agent clients send
# tool_choice "auto", which vLLM rejects without a tool-call parser. Headless nodes run no API
# server; under PD=1 every node runs its own instance with one.
{ [ "${NODE_RANK}" == "0" ] || [ "${PD:-0}" == "1" ]; } && \
    ARGS+=("${PARSER_ARGS[@]}")
[ "${FP8_RECIPE:-}" == "mxfp8" ] && ARGS+=(--quantization mxfp8)
if [ "${PREFIX_CACHING:-1}" == "1" ]; then
    ARGS+=(--enable-prefix-caching)
else
    ARGS+=(--no-enable-prefix-caching)
fi

# Multi-node: node 0 publishes its address and hosts the API server; the others join headless.
HEAD_IP_FILE="${EXP_DIR}/head_ip"
if [ "${NUM_NODES}" -gt 1 ] && [ "${PD:-0}" != "1" ]; then
    if [ "${NODE_RANK}" == "0" ]; then
        getent hosts "$(hostname)" | awk '{print $1}' | head -1 > "${HEAD_IP_FILE}"
    else
        until [ -s "${HEAD_IP_FILE}" ]; do sleep 2; done
        ARGS+=(--headless)
    fi
    # One multi-node world over all the job's nodes (TP groups may span nodes). The per-node
    # --data-parallel-size-local wiring does not work here: with one DP rank per node, vLLM
    # switches to a server per node and rejects --headless.
    ARGS+=(--nnodes "${NUM_NODES}" --node-rank "${NODE_RANK}" --master-addr "$(cat "${HEAD_IP_FILE}")"
           --master-port 29501)
fi
# shellcheck disable=SC2206  # EXTRA_ARGS is a flag list
ARGS+=(${EXTRA_ARGS:-})

# ── PD=1 over several nodes: vLLM instances behind vLLM's router ──────────────────
# The first PREFILL_NODES nodes run prefill instances (NixlConnector kv_producer), the rest decode
# instances (kv_consumer). Each instance is VLLM_PD_TP x VLLM_PD_DP GPUs with expert parallelism over
# all of them (EP = TP x DP); one spanning several nodes runs as one vLLM world over them (--nnodes,
# the others --headless), as aggregated multi-node runs do. Node 0 also runs vLLM's official router
# (vllm-project/router, `vllm-router --vllm-pd-disaggregation`) on port 5000: it sends each request
# to a prefill instance (and DP rank), then to a decode instance with the prefill's
# kv_transfer_params, and the decode instance pulls the KV / Mamba state over NIXL. Every engine (DP
# rank) publishes KV-cache events (ZMQ) so the router's kv_aware policy can score prefix reuse and
# load. Logs: server_prefill_node<N>.log / server_decode_node<N>.log, router.log.
#   PREFILL_NODES          prefill nodes (the rest decode)                     (default: 1)
#   VLLM_PD_TP / VLLM_PD_DP  TP and DP of each instance; TP x DP must be a multiple of 4 GPUs and
#                          divide each pool (default: 4 / 1, one TP4 instance per node; Ultra
#                          layout A: 8 / 4, one instance per 8-node pool)
#   ROUTER_PREFILL_POLICY  router policy of the prefill stage                  (default: kv_aware)
#   ROUTER_DECODE_POLICY   router policy of the decode stage                   (default: kv_aware)
#   VLLM_ROUTER_BIN        vllm-router binary, built from a release tag by tools/vllm-router/build.sh
#                          (PyPI's newest aarch64 wheel, 0.1.17, predates P/D KV events for decode
#                          and hybrid-model layouts)   (default: tools/vllm-router/v0.1.18/vllm-router)
if [ "${PD:-0}" == "1" ] && [ "${NUM_NODES}" -gt 1 ]; then
    P_NODES=${PREFILL_NODES:-1}
    (( P_NODES >= 1 && P_NODES < NUM_NODES )) || { echo "PREFILL_NODES must be 1-$((NUM_NODES - 1))"; exit 1; }
    VTP=${VLLM_PD_TP:-4}; VDP=${VLLM_PD_DP:-1}
    INST_NODES=$(( VTP * VDP / 4 ))
    (( VTP * VDP % 4 == 0 && P_NODES % INST_NODES == 0 && (NUM_NODES - P_NODES) % INST_NODES == 0 )) || {
        echo "VLLM_PD_TP x VLLM_PD_DP = $((VTP * VDP)) GPUs must be a multiple of 4 and divide both pools"; exit 1; }
    if (( NODE_RANK < P_NODES )); then
        ROLE=prefill; KV_ROLE=kv_producer; POOL_RANK=${NODE_RANK}
        [ -n "${PREFILL_NVLINK_HYBRID_RULE:-}" ] && \
            export VLLM_NVLINK_AGRS_HYBRID_RULE=${PREFILL_NVLINK_HYBRID_RULE}
    else
        ROLE=decode; KV_ROLE=kv_consumer; POOL_RANK=$(( NODE_RANK - P_NODES ))
    fi
    INST=${ROLE}_$(( POOL_RANK / INST_NODES )); IRANK=$(( POOL_RANK % INST_NODES ))
    unset UCX_TLS
    export VLLM_NIXL_SIDE_CHANNEL_HOST=$(hostname)
    export VLLM_SSM_CONV_STATE_LAYOUT=DS
    # Full 32-byte block hashes in the KV events, as the router's kv_aware policy computes them.
    export VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=0
    PORT=8000
    # vLLM offsets both event ports by the engine's DP rank: live 5557 + r, replay 5700 + r (clear of
    # each other and of NIXL's side channel at 5600 + r). Bind them to this node's address, not
    # tcp://*: the router checks its configured sources against the instance's /kv_event_sources and
    # resolves a wildcard there to the instance's head node, so a DP rank on any other node of a
    # multi-node instance never matched ("configured hybrid event sources do not match worker") and
    # the router dropped every rank's KV events.
    NODE_IP=$(getent hosts "$(hostname)" | awk '{print $1}' | head -1)
    mkdir -p "${EXP_DIR}/pd_hosts"
    echo "${NODE_IP}" > "${EXP_DIR}/pd_hosts/ip_$(hostname)"
    EVENTS="{\"enable_kv_cache_events\":true,\"publisher\":\"zmq\",\"endpoint\":\"tcp://${NODE_IP}:5557\",\"replay_endpoint\":\"tcp://${NODE_IP}:5700\",\"topic\":\"kv-events\"}"
    PD_ARGS=(
        --tensor-parallel-size "${VTP}" --data-parallel-size "${VDP}" --port "${PORT}"
        --kv-transfer-config "{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"${KV_ROLE}\"}"
        --no-disable-hybrid-kv-cache-manager
        --block-size "${PD_BLOCK_SIZE:-128}"
        --prefix-caching-hash-algo sha256_cbor
        --kv-events-config "${EVENTS}"
        # The router's kv_aware policy tokenizes each text / chat request through the instances'
        # /v1/*/render endpoints, which vLLM serves only with --enable-scale-out (403 otherwise:
        # the router then falls back with "preparation_rejected" and credits no cached prefix).
        --enable-scale-out
    )
    # vLLM's DeepSeek-V4.1 PD recipe: decode instances capture full decode-only CUDA graphs.
    [ "${NEMOTRON_H}" == "0" ] && [ "${ROLE}" == "decode" ] && \
        PD_ARGS+=(--compilation-config '{"mode":"VLLM_COMPILE","cudagraph_mode":"FULL_DECODE_ONLY"}')
    LOG="${SCRATCH}/server_${ROLE}_node${NODE_RANK}.log"
    trap 'exit 0' TERM
    trap '[ -n "${SERVER_PID:-}" ] && kill -TERM "${SERVER_PID}" 2>/dev/null
          [ -n "${ROUTER_PID:-}" ] && kill -TERM "${ROUTER_PID}" 2>/dev/null
          cp "${LOG}" "${EXP_DIR}/$(basename "${LOG}")" 2>/dev/null
          cp "${SCRATCH}/router.log" "${EXP_DIR}/router.log" 2>/dev/null' EXIT
    # pd_hosts/<role>_<instance>_<node in instance>: every node's hostname. The instance's first node
    # hosts its API server; DP rank r's engine runs on node r x TP / 4 of the instance.
    mkdir -p "${EXP_DIR}/pd_hosts"
    hostname > "${EXP_DIR}/pd_hosts/${INST}_${IRANK}"
    if (( INST_NODES > 1 )); then
        until [ -s "${EXP_DIR}/pd_hosts/${INST}_0" ]; do sleep 2; done
        PD_ARGS+=(--nnodes "${INST_NODES}" --node-rank "${IRANK}" --master-port 29501
                  --master-addr "$(getent hosts "$(cat "${EXP_DIR}/pd_hosts/${INST}_0")" | awk '{print $1}' | head -1)")
        (( IRANK > 0 )) && PD_ARGS+=(--headless)
    fi
    # PROFILE=1: nsys around each instance node, capture range driven by the client's
    # /start_profile and /stop_profile on every instance's API server (client.sh does that for P/D).
    PD_PRE=()
    if [ "${PROFILE:-0}" == "1" ]; then
        PD_PRE=(nsys profile -t cuda,nvtx --trace-fork-before-exec=true --cuda-graph-trace=node
                --capture-range=cudaProfilerApi --capture-range-end=repeat --sample=none --cpuctxsw=none
                -o "${EXP_DIR}/trace_${ROLE}_node${NODE_RANK}" --force-overwrite true)
    fi
    "${PD_PRE[@]}" vllm serve "${ARGS[@]}" "${PD_ARGS[@]}" > "${LOG}" 2>&1 &
    SERVER_PID=$!
    # Under PROFILE the client touches <exp dir>/done instead of cancelling the job: stop nsys with
    # SIGINT so it writes its report. Only the .nsys-rep is written in the job; export it to SQLite
    # afterwards (an export in the job can be cut off when the job ends).
    pd_profile_stop() {
        while kill -0 "${SERVER_PID}" 2>/dev/null && [ ! -f "${EXP_DIR}/done" ]; do sleep 10; done
        sleep 60
        kill -INT "${SERVER_PID}" 2>/dev/null
        wait "${SERVER_PID}"
        exit 0
    }
    if [ "${NODE_RANK}" != "0" ]; then
        [ "${PROFILE:-0}" == "1" ] && pd_profile_stop
        wait "${SERVER_PID}"
        touch "${EXP_DIR}/server_failed" "${EXP_DIR}/done"
        exit 1
    fi

    # Node 0: wait for every instance, read its cache layout, then start the router.
    N_INST=$(( NUM_NODES / INST_NODES ))
    until [ "$(ls "${EXP_DIR}"/pd_hosts/*_0 2>/dev/null | wc -l)" -ge "${N_INST}" ]; do sleep 2; done
    HEADS=$(ls "${EXP_DIR}"/pd_hosts/*_0)
    for f in ${HEADS}; do
        until curl -sf "http://$(cat "$f"):${PORT}/health" > /dev/null; do
            kill -0 "${SERVER_PID}" 2>/dev/null && [ ! -f "${EXP_DIR}/server_failed" ] || {
                echo "An instance exited during startup; see ${EXP_DIR}"
                touch "${EXP_DIR}/server_failed" "${EXP_DIR}/done"; exit 1; }
            sleep 5
        done
        # vLLM's cache config as the router sees it (vllm:cache_config_info): block sizes, hash
        # block size, Mamba cache mode. Saved per instance for the record.
        name=$(basename "$f"); name=${name%_0}
        curl -sf "http://$(cat "$f"):${PORT}/metrics" | grep '^vllm:cache_config_info' \
            > "${EXP_DIR}/cache_config_${name}.txt"
    done
    # The KV events hash prompt blocks of vLLM's prefix-hash block size, which for a hybrid model
    # is not --block-size: vLLM raises the attention block size until a page holds a Mamba state
    # (1152 tokens on nano-3.5). Take it from a prefill instance's cache config.
    label() { sed -n "s/.*[{,]$1=\"\\([0-9]*\\)\".*/\\1/p" "$2" | head -1; }
    CFG=$(ls "${EXP_DIR}"/cache_config_prefill_*.txt | head -1)
    HASH_BLOCK=$(label hash_block_size "${CFG}")
    [ -n "${HASH_BLOCK}" ] || HASH_BLOCK=$(label block_size "${CFG}")
    # DeepSeek-V4.1 (cache config reports no hash block size): vLLM hashes at the GCD of its
    # prefix-cacheable groups' block sizes, every group but the last (the compressor's scratch
    # buffer). Without bounded SWA replay (see the layout below) that includes the 32-token
    # sliding-window groups, so 32, not --block-size.
    if [ "${MODEL:-nanov3p5}" == "dsv41flash" ]; then
        HASH_BLOCK=$(sed -n 's/.*kv cache group sizes (\([0-9, ]*\)).*/\1/p' "${LOG}" | head -1 | tr -d ' ' |
            python3 -c "import math, sys; print(math.gcd(*map(int, sys.stdin.read().split(',')[:-1])))")
    fi
    ROUTER_ARGS=(--vllm-pd-disaggregation --host 0.0.0.0 --port 5000 --kv-connector nixl
                 --prefill-policy "${ROUTER_PREFILL_POLICY:-kv_aware}"
                 --decode-policy "${ROUTER_DECODE_POLICY:-kv_aware}"
                 --kv-event-block-size "${HASH_BLOCK:-${PD_BLOCK_SIZE:-128}}"
                 --worker-startup-timeout-secs 3600 --request-timeout-secs 21600
                 # The router's default admission cap (--max-concurrent-requests 32768, a token
                 # bucket refilled at that rate per second) never binds at our loads; past it,
                 # requests would wait in a 100-slot queue for up to 60 s, then fail.
                 --log-level "${ROUTER_LOG_LEVEL:-info}")
    # DP-aware routing: each instance URL serves VDP engines, addressed as URL@rank.
    (( VDP > 1 )) && ROUTER_ARGS+=(--intra-node-data-parallel-size "${VDP}")
    # The router credits a cached prefix only on engines whose cache identity it has verified,
    # which takes a layout: the prefix-hash block size and seed, and the KV cache groups in vLLM's
    # order. Nemotron's groups (vLLM's "kv cache group sizes (...)" log line) are the Mamba layers
    # split into groups of the attention-layer count, then one full-attention group: Mamba comes
    # first in the layer order. DeepSeek-V4.1's are the sliding-window (128-token) MLA layers, the
    # compressed sparse MLA cache (2 tokens per state), then the compressor's scratch buffer. With
    # TP > 1 under EP (sequence-parallel MoE) vLLM turns its bounded SWA replay off, so the router
    # profile for DeepSeek-V4.1-Flash minus prefix_replay_tokens. One rank entry per DP rank.
    # ROUTER_KV_LAYOUT replaces it with a file.
    GROUP_BLOCKS=$(sed -n 's/.*kv cache group sizes (\([0-9, ]*\)).*/\1/p' "${LOG}" | head -1 | tr -d ' ')
    LAYOUT=${ROUTER_KV_LAYOUT:-${EXP_DIR}/router_kv_layout.json}
    LAYOUT_URLS=()
    for f in ${HEADS}; do
        case "$(basename "$f")" in prefill_*) policy=${ROUTER_PREFILL_POLICY:-kv_aware} ;; *) policy=${ROUTER_DECODE_POLICY:-kv_aware} ;; esac
        [ "${policy}" == "kv_aware" ] && LAYOUT_URLS+=("http://$(cat "$f"):${PORT}")
    done
    if [ -z "${ROUTER_KV_LAYOUT:-}" ] && [ -n "${GROUP_BLOCKS}" ] && \
        [ "${#LAYOUT_URLS[@]}" -gt 0 ]; then
        python3 - "${LAYOUT}" "${HF_MODEL}" "${HASH_BLOCK}" "${GROUP_BLOCKS}" "${PYTHONHASHSEED:-vllm-none-hash}" \
            "${VDP}" "${MODEL:-nanov3p5}" "${LAYOUT_URLS[@]}" <<'PY'
import json, sys
out, model, hash_block, blocks, seed, dp, alias, *urls = sys.argv[1:]
blocks = [int(b) for b in blocks.split(",") if b]
if alias == "dsv41flash":
    groups = [{"kind": "sliding_window_mla", "block_size": b, "sliding_window": 128}
              for b in blocks[:-2]]
    groups.append({"kind": "mla_attention", "block_size": blocks[-2], "cache_role": "sparse",
                   "tokens_per_state": "2"})
    groups.append({"kind": "scratch", "block_size": blocks[-1], "tokens_per_state": "1"})
else:
    groups = [{"kind": "mamba", "block_size": b, "mamba_cache_mode": "align"} for b in blocks[:-1]]
    groups.append({"kind": "full_attention", "block_size": blocks[-1]})
ranks = [{"rank": r, "model": model, "hash_block_size": int(hash_block), "hash_seed": seed,
          "partial_hash_hits": False, "speculative_tokens": 0, "groups": groups}
         for r in range(int(dp))]
json.dump({url: {"ranks": ranks} for url in urls}, open(out, "w"), indent=1)
PY
    fi
    [ -s "${LAYOUT}" ] && ROUTER_ARGS+=(--kv-hybrid-layout "${LAYOUT}")
    # --kv-event-topic (below) needs the served model too.
    [ "${#LAYOUT_URLS[@]}" -gt 0 ] && ROUTER_ARGS+=(--kv-event-model "${HF_MODEL}")
    for f in ${HEADS}; do
        name=$(basename "$f"); name=${name%_0}
        url="http://$(cat "$f"):${PORT}"
        case "${name}" in
            prefill_*) ROUTER_ARGS+=(--prefill "${url}"); policy=${ROUTER_PREFILL_POLICY:-kv_aware} ;;
            *) ROUTER_ARGS+=(--decode "${url}"); policy=${ROUTER_DECODE_POLICY:-kv_aware} ;;
        esac
        # KV events (live + replay, one endpoint per DP rank, on the node running that rank's
        # engine) for prefix-reuse and load scoring; the router accepts them only for a stage whose
        # policy is kv_aware.
        if [ "${policy}" == "kv_aware" ]; then
            live=(); replay=(); topics=()
            for (( r = 0; r < VDP; r++ )); do
                h=$(cat "${EXP_DIR}/pd_hosts/${name}_$(( r * VTP / 4 ))")
                # The address that rank's node bound its publishers to (see EVENTS).
                ip=$(cat "${EXP_DIR}/pd_hosts/ip_${h}")
                live+=("tcp://${ip}:$(( 5557 + r ))"); replay+=("tcp://${ip}:$(( 5700 + r ))"); topics+=(kv-events)
            done
            ROUTER_ARGS+=(--pd-kv-events "${url}=$(IFS=,; echo "${live[*]}")"
                          --kv-event-replay-source "${url}=$(IFS=,; echo "${replay[*]}")"
                          --kv-event-topic "${url}=$(IFS=,; echo "${topics[*]}")")
        fi
    done
    cat > "${EXP_DIR}/config.env" <<EOF
EXP_NAME=${EXP_NAME:-run}
SLURM_JOB_ID=${SLURM_JOB_ID}
TOKENIZER=${HF_MODEL}
FRAMEWORK=vllm MODEL=${MODEL:-nanov3p5} NODES=${NUM_NODES} PD=1 PREFILL_NODES=${P_NODES} VLLM_PD_TP=${VTP} VLLM_PD_DP=${VDP} PREFIX_CACHING=${PREFIX_CACHING:-1} ROUTER=${VLLM_ROUTER_BIN:-tools/vllm-router/v0.1.18/vllm-router} ROUTER_PREFILL_POLICY=${ROUTER_PREFILL_POLICY:-kv_aware} ROUTER_DECODE_POLICY=${ROUTER_DECODE_POLICY:-kv_aware} ROUTER_KV_BLOCK=${HASH_BLOCK} ROUTER_KV_LAYOUT=${ROUTER_KV_LAYOUT:-} PROFILE=${PROFILE:-0}
CMD=vllm serve ${ARGS[*]} ${PD_ARGS[*]}
ROUTER_CMD=vllm-router ${ROUTER_ARGS[*]}
EOF
    ROUTER_BIN=${VLLM_ROUTER_BIN:-tools/vllm-router/v0.1.18/vllm-router}
    [ -x "${ROUTER_BIN}" ] || { echo "No vllm-router at ${ROUTER_BIN}; build it with tools/vllm-router/build.sh"
                                touch "${EXP_DIR}/server_failed" "${EXP_DIR}/done"; exit 1; }
    "${ROUTER_BIN}" "${ROUTER_ARGS[@]}" > "${SCRATCH}/router.log" 2>&1 &
    ROUTER_PID=$!
    until curl -sf localhost:5000/v1/models > /dev/null; do
        kill -0 "${ROUTER_PID}" 2>/dev/null || { echo "Router exited; see ${EXP_DIR}/router.log"
                                                 touch "${EXP_DIR}/server_failed" "${EXP_DIR}/done"; exit 1; }
        sleep 5
    done
    echo "Server ready."
    echo "Server reachable at: http://$(hostname):5000/v1"
    hostname > "${EXP_DIR}/host.tmp" && mv "${EXP_DIR}/host.tmp" "${EXP_DIR}/host"
    [ "${PROFILE:-0}" == "1" ] && pd_profile_stop
    wait -n "${SERVER_PID}" "${ROUTER_PID}"
    touch "${EXP_DIR}/server_failed" "${EXP_DIR}/done"
    exit 1
fi

# ── PD=1: prefill/decode disaggregation on one node ───────────────────────────
# One prefill instance on GPUs [0, PREFILL_GPUS) and one decode instance on the rest, each a
# separate `vllm serve` with TP = its GPU count, linked by the NixlConnector (the prefill instance
# keeps each request's KV / Mamba state; the decode instance pulls it over NIXL, as in vLLM's hybrid
# SSM P/D: https://vllm.ai/blog/2026-04-21-hybrid-ssm-disagg). vllm_pd_proxy.py serves port 5000
# and runs every request on both. Logs: server_prefill.log, server_decode.log, proxy.log.
if [ "${PD:-0}" == "1" ]; then
    [ "${NUM_NODES}" == "1" ] || { echo "PD=1 supports one node for now"; exit 1; }
    P_GPUS=${PREFILL_GPUS:-2}
    D_GPUS=$((4 - P_GPUS))
    (( P_GPUS > 0 && D_GPUS > 0 )) || { echo "PREFILL_GPUS must be 1-3"; exit 1; }
    # The cluster sets UCX_TLS=tcp, which keeps NIXL off the GPU transports; let UCX choose.
    unset UCX_TLS
    export VLLM_NIXL_SIDE_CHANNEL_HOST=$(hostname)
    # Mamba conv-state layout for NIXL transfers. vLLM's blog needs it only for different P/D TP
    # sizes; vLLM's router docs and Dynamo's Nemotron recipes set it on both stages always.
    export VLLM_SSM_CONV_STATE_LAYOUT=DS
    PD_ARGS=(
        --data-parallel-size 1
        --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_both"}'
        # The hybrid KV cache manager, which the NixlConnector's Mamba state transfer needs.
        --no-disable-hybrid-kv-cache-manager
        --block-size "${PD_BLOCK_SIZE:-128}"
    )
    trap 'exit 0' TERM
    trap 'for p in ${PIDS:-}; do kill -TERM "$p" 2>/dev/null; done
          for f in server_prefill server_decode proxy; do
              cp "${SCRATCH}/$f.log" "${EXP_DIR}/$f.log" 2>/dev/null; done' EXIT
    cat > "${EXP_DIR}/config.env" <<EOF
EXP_NAME=${EXP_NAME:-run}
SLURM_JOB_ID=${SLURM_JOB_ID}
TOKENIZER=${HF_MODEL}
FRAMEWORK=vllm MODEL=${MODEL:-nanov3p5} NODES=1 PD=1 PREFILL_GPUS=${P_GPUS} PREFILL_TP=${P_GPUS} DECODE_TP=${D_GPUS} PREFIX_CACHING=${PREFIX_CACHING:-1} FP8_RECIPE=${FP8_RECIPE:-} PROFILE=${PROFILE:-0}
CMD=vllm serve ${ARGS[*]} ${PD_ARGS[*]}
EOF
    gpus() { seq -s, "$1" "$(( $1 + $2 - 1 ))"; }
    VLLM_NIXL_SIDE_CHANNEL_PORT=5600 CUDA_VISIBLE_DEVICES=$(gpus 0 "${P_GPUS}") \
        vllm serve "${ARGS[@]}" "${PD_ARGS[@]}" --tensor-parallel-size "${P_GPUS}" --port 8100 \
        > "${SCRATCH}/server_prefill.log" 2>&1 &
    PIDS="$!"
    VLLM_NIXL_SIDE_CHANNEL_PORT=5700 CUDA_VISIBLE_DEVICES=$(gpus "${P_GPUS}" "${D_GPUS}") \
        vllm serve "${ARGS[@]}" "${PD_ARGS[@]}" --tensor-parallel-size "${D_GPUS}" --port 8200 \
        > "${SCRATCH}/server_decode.log" 2>&1 &
    PIDS="${PIDS} $!"
    for f in server_prefill server_decode; do
        until grep -q "Application startup complete." "${SCRATCH}/$f.log" 2>/dev/null; do
            for p in ${PIDS}; do
                kill -0 "$p" 2>/dev/null && continue
                echo "A vLLM instance exited during startup; see ${EXP_DIR}/$f.log"
                touch "${EXP_DIR}/server_failed" "${EXP_DIR}/done"
                exit 1
            done
            sleep 5
        done
    done
    python3 inference-bench/server/vllm_pd_proxy.py --port 5000 \
        --prefill localhost:8100 --decode localhost:8200 > "${SCRATCH}/proxy.log" 2>&1 &
    PIDS="${PIDS} $!"
    until curl -sf localhost:5000/health > /dev/null; do sleep 2; done
    echo "Server ready."
    echo "Server reachable at: http://$(hostname):5000/v1"
    hostname > "${EXP_DIR}/host.tmp" && mv "${EXP_DIR}/host.tmp" "${EXP_DIR}/host"
    # Serve until one process exits (a failure) or the client's scancel stops the job.
    # shellcheck disable=SC2086
    wait -n ${PIDS}
    touch "${EXP_DIR}/server_failed" "${EXP_DIR}/done"
    exit 1
fi

# Live log on node-local scratch; the EXIT trap (normal exit, failure, or SIGTERM from a client's
# scancel) stops the server and copies the log to EXP_DIR as server_node<N>.log.
LOG="${SCRATCH}/server_node${NODE_RANK}.log"
# SIGTERM is the normal stop: exit 0 (after the EXIT trap below), since a non-zero exit would make
# KillOnBadExit SIGKILL the other nodes while they copy their logs.
trap 'exit 0' TERM
trap '[ -n "${SERVER_PID:-}" ] && kill -TERM "${SERVER_PID}" 2>/dev/null
      cp "${LOG}" "${EXP_DIR}/server_node${NODE_RANK}.log" 2>/dev/null' EXIT
if [ "${NODE_RANK}" == "0" ]; then
    # client.sh finds this directory by the SLURM_JOB_ID line and reads TOKENIZER from it.
    cat > "${EXP_DIR}/config.env" <<EOF
EXP_NAME=${EXP_NAME:-run}
SLURM_JOB_ID=${SLURM_JOB_ID}
TOKENIZER=${HF_MODEL}
FRAMEWORK=vllm MODEL=${MODEL:-nanov3p5} NODES=${NUM_NODES} TP=${TP} DP=${DP} EP=$((TP * DP)) PREFIX_CACHING=${PREFIX_CACHING:-1} FP8_RECIPE=${FP8_RECIPE:-} NVLINK_AGRS=${NVLINK_AGRS:-0} NVLINK_HYBRID_THRESHOLD=${NVLINK_HYBRID_THRESHOLD:-} NVLINK_HYBRID_COMBINE_THRESHOLD=${NVLINK_HYBRID_COMBINE_THRESHOLD:-} NVLINK_HYBRID_RULE=${NVLINK_HYBRID_RULE:-global} PREFILL_NVLINK_HYBRID_RULE=${PREFILL_NVLINK_HYBRID_RULE:-} SP_SHARED_TP=${SP_SHARED_TP:-0} PROFILE=${PROFILE:-0}
CMD=vllm serve ${ARGS[*]}
EOF
fi

PRE=()
if [ "${PROFILE:-0}" == "1" ]; then
    PRE=(nsys profile -t cuda,nvtx --trace-fork-before-exec=true --cuda-graph-trace=node
         --capture-range=cudaProfilerApi --capture-range-end=repeat --sample=none --cpuctxsw=none
         -o "${EXP_DIR}/trace_node${NODE_RANK}" --force-overwrite true)
fi
"${PRE[@]}" vllm serve "${ARGS[@]}" > "${LOG}" 2>&1 &
SERVER_PID=$!

# Serve until the server exits. Normally the client job's scancel ends the deployment (SIGTERM;
# the EXIT trap stops the server). Under PROFILE the client skips scancel and touches
# <exp dir>/done instead: each node waits for it, gives nsys time to write the report of the last
# capture range, then stops it with SIGINT, which nsys handles by finalizing the report.
serve() {
    if [ "${PROFILE:-0}" == "1" ]; then
        while kill -0 "${SERVER_PID}" 2>/dev/null && [ ! -f "${EXP_DIR}/done" ]; do sleep 10; done
        sleep 60
        kill -INT "${SERVER_PID}" 2>/dev/null
        wait "${SERVER_PID}"
        # Only the .nsys-rep is written in the job. Export to SQLite afterwards with an nsys at
        # least as new as the one installed here (older ones cannot open its reports).
        exit 0
    fi
    wait "${SERVER_PID}"
    local status=$?
    # The server exited on its own: a failure. Tell a waiting client, and exit non-zero so Slurm
    # stops every node (KillOnBadExit).
    touch "${EXP_DIR}/server_failed" "${EXP_DIR}/done"
    exit $(( status == 0 ? 1 : status ))
}

[ "${NODE_RANK}" != "0" ] && serve

# Node 0: wait for the API server, then advertise it to client.sh. The Python (uvicorn) frontend
# logs "Application startup complete.", the Rust one (VLLM_USE_RUST_FRONTEND=1) "OpenAI server is
# ready to accept requests".
until grep -q -e "Application startup complete." -e "OpenAI server is ready to accept requests" \
        "${LOG}" 2>/dev/null; do
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
        echo "Server exited during startup; see ${EXP_DIR}/server_node${NODE_RANK}.log"
        touch "${EXP_DIR}/server_failed" "${EXP_DIR}/done"
        exit 1
    fi
    sleep 5
done
echo "Server ready."
echo "Server reachable at: http://$(hostname):5000/v1"
hostname > "${EXP_DIR}/host.tmp" && mv "${EXP_DIR}/host.tmp" "${EXP_DIR}/host"  # atomic: client.sh reads it
serve
