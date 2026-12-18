# Reproducing the ISC'26 paper experiments (nvl_hybrid)

This guide reruns every experiment behind the paper's four figures on the GB200 NVL72 cluster and
regenerates the figures. You need the cluster (Slurm, pyxis, `/lustre`), not anyone's home directory.

Each run occupies one NVL72 rack: 16 nodes (64 GPUs), with 8 nodes in the prefill pool and 8 in
the decode pool.

| Figure | What | Runs (`queues/isc_paper.txt`) |
|---|---|---|
| 1 | Time of an agent turn (TTFT / decode / tools) | the Megatron `nvl_hybrid` SWE runs of Figure 2 |
| 2 | P90 TPOT vs. throughput, SWE agents | 4 Megatron Inference + 4 vLLM runs |
| 3 | Decode-step kernel breakdown | 6 Nsight Systems trace runs |
| 4 | P90 TPOT vs. throughput, chat (WildChat-1M) | 5 Megatron Inference + 4 vLLM runs |

## 1. Code

The code is on the `mlsys-disagg` branch of `github.com/sidsingh-nvidia/Megatron-LM`:

```bash
git clone -b mlsys-disagg https://github.com/sidsingh-nvidia/Megatron-LM.git
cd Megatron-LM        # run every command below from the repo root
```

Megatron Core version:
- **Paper runs:** used Megatron Core as of `2fb09f5b4` ("nvl_hybrid: per-collective thresholds and
  the local mode rule").
- **Branch tip:** adds `b7a530662`, a faster TRT-LLM BF16 finalize kernel. It speeds up the routed
  MoE for both dispatchers.

To match the paper exactly, keep the tip's `inference-bench/` but take the older core:

```bash
git checkout 2fb09f5b4 -- megatron/
```

The vLLM side runs vLLM 0.32.0 from a container image. Our `nvl_hybrid` integration is a vLLM
general plugin (`server/vllm_nvlink_agrs_plugin/`) that `launch_vllm.sh` puts on the `PYTHONPATH`,
so nothing gets installed into vLLM itself.

## 2. One-time setup

### 2.1 `inference-bench/cluster.env`

This file is git-ignored. Create it with the content below. Everything on `/lustre` is the
paper's own copy and is readable by any cluster user. Change only the lines marked `CHANGE`.

```bash
export SBATCH_ACCOUNT=<your account>                     # CHANGE
export SBATCH_PARTITION=batch
export SBATCH_QOS=interactive
# CHANGE: the second mount is the directory that holds your Megatron-LM checkout.
export INFERENCE_BENCH_MOUNTS=/lustre:/lustre,<dir of your checkout>:<dir of your checkout>,/raid/scratch:/raid/scratch
export INFERENCE_BENCH_SCRATCH=/raid/scratch
export INFERENCE_BENCH_SERVE_IMAGE=${INFERENCE_BENCH_SERVE_IMAGE:-/lustre/fsw/portfolios/nemotron/users/aditomar/images/mcore_inference+fa4b38+deepep+nixl.sqsh}
export INFERENCE_BENCH_VLLM_IMAGE=/lustre/fsw/portfolios/llmservice/users/sidsingh/containers/vllm+vllm-openai+v0.32.0-aarch64.sqsh
export HF_HOME=<your HF cache on /lustre>                # CHANGE, see 2.4
export INFERENCE_BENCH_FI_AUTOTUNE_DIR=<a writable dir>  # CHANGE (optional; vLLM FlashInfer autotune cache)
# Megatron (mcore) checkpoint of Nemotron 3 Ultra, converted with convert/convert_ultra_tp8ep8.sh.
export ULTRA_MCORE_OUT=/lustre/fsw/portfolios/llmservice/users/sidsingh/checkpoints/nemotron-3-ultra-550b-mcore
```

`cluster.env.example` documents every variable.

### 2.2 vLLM router (vLLM runs only)

The vLLM runs route requests with `vllm-router` v0.1.18. There is no aarch64 release, so you build
it once. `build.sh` installs its build dependencies with `apt-get` inside the container. Run it on
a compute node:

```bash
source inference-bench/cluster.env
srun -N 1 --gpus-per-node=4 -q interactive -t 1:00:00 --container-image=$INFERENCE_BENCH_VLLM_IMAGE \
    --container-mounts=$INFERENCE_BENCH_MOUNTS --container-workdir=$PWD \
    bash tools/vllm-router/build.sh v0.1.18      # -> tools/vllm-router/v0.1.18/vllm-router
```

### 2.3 SWE-agent harness (SWE runs only)

The SWE agents are mini-SWE-agent. Their shell commands run in remote OpenSandbox containers.

1. Create the harness venv:
   ```bash
   cd inference-bench/agentic-swe
   uv venv --python 3.13 .venv && uv pip install --python .venv/bin/python -r requirements.txt
   cd -
   ```
   Without `inference-bench/agentic-swe/.venv`, `server/ramp_agents.sh` falls back to a venv in
   the paper author's home directory, which you cannot read.
2. Get an OpenSandbox API key from the paper authors and export it in the shell you submit from:
   ```bash
   export OPENSANDBOX_API_KEY=<key>
   ```
   `server/client.sh` has the sandbox endpoint built in; set `OPENSANDBOX_DOMAIN` to use another.

### 2.4 Hugging Face cache

`HF_HOME` must hold these, and the jobs need write access to it:

1. **The Ultra checkpoint** `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16`, about 1.1 TB. vLLM
   serves it directly, and Megatron reads its tokenizer.
2. **The WildChat-1M dataset** `allenai/WildChat-1M`, for the chat and trace runs. It is gated:
   accept its terms on huggingface.co first, then log in with `huggingface-cli login`.

```bash
HF_HOME=<your HF cache> huggingface-cli download nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16
HF_HOME=<your HF cache> huggingface-cli download --repo-type dataset allenai/WildChat-1M
```

The paper's own cache, `/lustre/fsw/portfolios/llmservice/users/sidsingh/hf_home`, is readable but
not writable. Pointing `HF_HOME` at it with `HF_HUB_OFFLINE=1` may work, but this is untested.

### 2.5 Plotting environment (figures only)

```bash
uv venv .venv-pssg && uv pip install --python .venv-pssg/bin/python pandas seaborn matplotlib \
    "pssgplot @ git+https://github.com/hpcgroup/pssg-plots"
```

The figures use the Gill Sans font. Without it, matplotlib falls back to another font and prints
warnings.

## 3. Run the experiments

`queues/isc_paper.txt` holds every run, one `run.sh` call per line, with the exact settings the
paper used. `run_queue.sh` submits them only as fast as the per-user client-job limit allows
(`MAX_CLIENTS=8`):

```bash
source inference-bench/cluster.env
nohup inference-bench/run_queue.sh inference-bench/queues/isc_paper.txt > isc_paper_queue.log 2>&1 &
```

Any single line also runs on its own:

```bash
inference-bench/run.sh inference-bench/configs/disagg/ultrav3_pd_swe.env DISPATCHER=nvl_hybrid \
    PREFILL_HYBRID_RULE=local BENCH="50 100 150 200 250" EXP_NAME=ultra_pd_swe_hybrid_local
```

**What each run submits.** `run.sh` submits two jobs:
1. A 16-node server job, with `--segment 16` so that all nodes share one NVLink domain.
2. A 1-node client job, which shuts the server down when it finishes.

**How long the runs take.**
- SWE runs: 10 minutes per agent count, plus the time to load the model.
- Chat runs: a 2-minute warmup per level, then either one 10-minute window (low loads) or two
  5-minute windows (high loads).

**Where results go.** Each run writes to `inference-bench/experiments/<timestamp>_<EXP_NAME>/`:

| Run type | Files |
|---|---|
| SWE | `ramp/w<N>/.../calls.jsonl` (one record per LLM call) |
| Chat | `steady.jsonl` (one record per window) |
| All | `config.env` (resolved settings), `server_*.log` |

**Key settings** (`configs/disagg/ultrav3_pd_swe.env` documents the rest):

| Setting | Values |
|---|---|
| Megatron dispatcher | `DISPATCHER=nvl_hybrid` or `deepep` |
| `nvl_hybrid` options | threshold 1024 EP-wide tokens; `PREFILL_HYBRID_RULE=local` puts the prefill pool on the per-rank mode rule |
| vLLM dispatcher | `nvl_hybrid` = `NVLINK_HYBRID_THRESHOLD=1024 PREFILL_NVLINK_HYBRID_RULE=local`; omit them for vLLM's default, FlashInfer's one-sided NVLink all-to-all |
| Shared expert | both vLLM configurations use `SP_SHARED_TP=1` (shared expert sharded over TP) |

## 4. Decode-step traces (Figure 3)

The trace runs write one Nsight Systems report per GPU (Megatron) or per node (vLLM). Export the
decode reports to SQLite after the jobs finish, never inside them. Run each export with the nsys of
the image that recorded the report.

**Megatron.** Export one decode GPU per data-parallel replica, ranks 32, 40, 48 and 56:

```bash
source inference-bench/cluster.env
H=inference-bench/experiments/<ts>_ultra_pd_decode_trace_hybrid
D=inference-bench/experiments/<ts>_ultra_pd_decode_trace_deepep
srun -N 1 --gpus-per-node=4 -q interactive --container-image=$INFERENCE_BENCH_SERVE_IMAGE \
    --container-mounts=$INFERENCE_BENCH_MOUNTS --container-workdir=$PWD bash -c \
    "for f in $H/trace_rank{32,40,48,56}.nsys-rep $D/trace_rank{32,40,48,56}.nsys-rep; do
         nsys export --type sqlite --force-overwrite true -o \${f%.nsys-rep}.sqlite \$f & done; wait"
```

**vLLM.** Export decode nodes 8 and 10. The vLLM job installs a newer nsys than the Megatron image
has, and `export_nsys_vllm.sh` installs the same version again:

```bash
srun -N 1 --gpus-per-node=4 -q interactive --container-image=$INFERENCE_BENCH_VLLM_IMAGE \
    --container-mounts=$INFERENCE_BENCH_MOUNTS --container-workdir=$PWD \
    bash inference-bench/analysis/export_nsys_vllm.sh \
    inference-bench/experiments/<ts>_ultra_pd_decode_trace_vllm_*/trace_decode_node{8,10}.1.nsys-rep
```

**Breakdown.** Compute it per decode step, without the shared expert. The plotting script reads
the CSVs from `analysis/decode_breakdown/`:

```bash
python3 inference-bench/analysis/decode_step_breakdown.py --drop-shared-expert --batches 25 100 250 400 \
    --run nvl_hybrid=$(ls $H/trace_rank*.sqlite | paste -sd,) --run DeepEP=$(ls $D/trace_rank*.sqlite | paste -sd,) \
    --out inference-bench/analysis/decode_breakdown/ultra_pd_decode_breakdown.csv
python3 inference-bench/analysis/decode_step_breakdown.py --drop-shared-expert --batches 100 250 400 \
    --run nvl_hybrid=<vllm_hybrid dir>/trace_decode_node8.sqlite,<...>/trace_decode_node10.sqlite \
    --run FlashInfer=<vllm_fi_a2a dir>/trace_decode_node8.sqlite,<...>/trace_decode_node10.sqlite \
    --out inference-bench/analysis/decode_breakdown/ultra_pd_decode_breakdown_vllm.csv
```

The 150-request vLLM batch is a separate pair of runs. Compute it the same way with
`--batches 150`, and append its rows to the vLLM CSV. Each breakdown takes about 5 minutes per run.

## 5. Figures

`analysis/paper_figures_pssg.py` names the paper's own run directories in the following tables.
Your runs get new timestamps, so replace the directory names with yours:

| Table | Figure |
|---|---|
| `PANELS`, `DECODE_SHARE_RUN` | Figures 1 and 2 |
| `WC_PANELS` | Figure 4 |

Then render each figure:

```bash
P=.venv-pssg/bin/python; F=inference-bench/analysis/paper_figures_pssg.py; OUT=<output dir>
$P $F --out-dir $OUT --only decode_share       # Figure 1: pd_swe_decode_share.pdf
$P $F --out-dir $OUT --only swe_paretos        # Figure 2: pd_swe_latency_tput.pdf
$P $F --out-dir $OUT --only decode_breakdown   # Figure 3: pd_decode_breakdown.pdf
$P $F --out-dir $OUT --only chat_paretos       # Figure 4: pd_chat_latency_tput.pdf
```

The paper's metric definitions:
- **Windows:** SWE levels use minutes 1 to 10. Chat levels use the windows after the warmup.
- **Latency metrics:** P90 TPOT excludes the TTFT. An SLO is met only if P90 TTFT ≤ 2 s.
- **Speedups:** each speedup is a ratio of throughputs at an SLO, interpolated linearly in the
  P90 TPOT.

The code is in `paper_figures_pssg.py` (`tput_at_tpot`, `meets_ttft_slo`) and
`plot_swe_ramp_interactivity.py` (`level_stats`).

## 6. Expect some variance

- **SWE runs are not repeatable call for call.** Each agent's trajectory depends on the model's
  outputs, so two runs issue different calls. In the paper's two repeats of every SWE
  configuration, the P90 TPOT at a load level differed by at most 2.6% and the throughput by at
  most 4%.
- **Speedups at tight SLOs are sensitive.** The baseline's curve is nearly flat there, so a small
  change in its TPOT shifts its throughput at the SLO by a lot.
- **Large chat loads stress prefill.** At 2048 concurrent requests and above, the prefill pool
  falls behind and the P90 TTFT exceeds the 2 s bound. This is why the paper's chat curves stop
  at 1024.
