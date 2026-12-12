# Runbook: EP dispatch anatomy (ours vs DeepEP vs FlashInfer)

Instructions for an agent (or a person) to reproduce, extend or re-plot the per-MoE-layer
breakdown in `EP_DISPATCH_ANATOMY.md`. Every step below is one Slurm job on **one GB200 node with
4 GPUs** (EP4), one task per GPU. Read `EP_DISPATCH_ANATOMY.md` first for what is measured and why.

## 0. Prerequisites

| What | Value used | Notes |
|---|---|---|
| Megatron image (ours + DeepEP) | `INFERENCE_BENCH_SERVE_IMAGE` in `inference-bench/cluster.env` (`mcore_inference+fa4b38+deepep+nixl.sqsh`) | must contain DeepEP **2.5.0** (`deep_ep.EPBuffer`) |
| vLLM image (FlashInfer) | `INFERENCE_BENCH_VLLM_IMAGE` in `inference-bench/cluster.env` (`vllm-openai v0.32.0`) | FlashInfer **0.7.0.post1** and `nvcc` (the FlashInfer timeline JIT-compiles) |
| Mounts | the repo checkout and `/lustre` | every launcher `cd`s to the repo root from its own path |
| Slurm | 1 node, `--ntasks-per-node 4 --gpus-per-node 4`, `-q interactive` is enough | launchers read `SLURM_PROCID` / `SLURM_LOCALID` / `SLURM_NTASKS` and use `MASTER_ADDR=127.0.0.1` (single node only) |

Run every launcher **as the job's per-task command** (srun runs it once per GPU). All results land
in `inference-bench/microbench/results/`.

### Submitting

With plain Slurm (from the repo root, after `source inference-bench/cluster.env`):

```bash
srun -N 1 --ntasks-per-node 4 --gpus-per-node 4 -q interactive -t 0:40:00 \
  --container-image "$INFERENCE_BENCH_SERVE_IMAGE" --container-mounts "$INFERENCE_BENCH_MOUNTS" \
  bash inference-bench/microbench/run_ep_dispatch_anatomy.sh
```

With the slurm-broker MCP tools: `slurm_run` (blocking) or `slurm_submit` (detached) with
`image`, `mounts` (`<checkout root>:<checkout root>`, `/lustre:/lustre`), `nodes: 1`,
`ntasks_per_node: 4`, `gpus_per_node: 4`, `qos: interactive`, `partition: batch`, and
`command: ["bash", "-c", "ENV=... bash <abs path>/inference-bench/microbench/run_<x>.sh"]`.
Pass knobs as environment variables in that command string (see each step). Long blocking runs
move to the background after ~2 minutes; wait for the completion notification instead of polling.

## 1. Graph-level timing (fast overview, ~10 min, Megatron image)

```bash
OUT_TAG=<tag> bash inference-bench/microbench/run_ep_dispatch_anatomy.sh
# optional: RUNS='--backend agv;--backend deepep'  EXTRA_ARGS='--tokens 8 256 --iters 30'
```

- Backends: `agv` (our multicast all-gather), `a2a` (our all-to-all), `deepep`.
- Output: `results/ep_anatomy_<tag>.log|csv`, µs per MoE layer = graph replay / L (L = 48 Ultra MoE
  layers), max over ranks, per token count.
- Variants: ours `step` (layer 1 runs the per-step metadata kernel, as served), `nometa`,
  `dispatch`, `combine`, `meta` (metadata kernel alone, per call); DeepEP `step` (fresh layout per
  layer), `cached` (DeepEP's cached-handle mode), `dispatch`, `dispatch_cached`.

## 2. In-kernel timelines (the breakdown, ~10-20 min each)

Each tool stamps `%globaltimer` into a **measurement-only copy** of the library's kernels in `/tmp`
at runtime (nothing installed is modified), times a 16-layer CUDA graph, and prints per-rank
medians of every segment of the steady-state layers plus a closure check
(`sum of segments` ~= `layer = ...` ~= `graph replay / layers`). Always also run `--plain` (no
probes) to report the probes' overhead.

```bash
# DeepEP (Megatron image)
OUT_TAG=<tag> ARGS='--tokens 8 256 --layers 16' bash inference-bench/microbench/run_deepep_layer_timeline.sh
OUT_TAG=<tag> MASTER_PORT=29901 ARGS='--tokens 8 256 --layers 16 --plain' bash inference-bench/microbench/run_deepep_layer_timeline.sh

# ours (Megatron image); --backend agv | a2a
OUT_TAG=<tag> ARGS='--backend agv --tokens 8 256 --layers 16' bash inference-bench/microbench/run_ours_layer_timeline.sh
OUT_TAG=<tag> MASTER_PORT=29951 ARGS='--backend agv --tokens 8 256 --layers 16 --plain' bash inference-bench/microbench/run_ours_layer_timeline.sh
# (repeat both with --backend a2a)

# FlashInfer as vLLM 0.32 calls it (vLLM image; first run JIT-compiles for a few minutes)
OUT_TAG=<tag> ARGS='--tokens 8 256 --layers 16' bash inference-bench/microbench/run_flashinfer_layer_timeline.sh
OUT_TAG=<tag> MASTER_PORT=29991 ARGS='--tokens 8 256 --layers 16 --plain' bash inference-bench/microbench/run_flashinfer_layer_timeline.sh
```

Outputs: `results/deepep_layers_<tag>.log`, `results/ours_layers_<tag>.log`,
`results/fi_layers_<tag>.log` (appended; one block per mode and token count).

Use a different `MASTER_PORT` for back-to-back runs inside one job. `*.log` is gitignored under
`inference-bench/`: `git add -f` the logs a figure depends on.

Optional extras:
- `run_flashinfer_anatomy.sh` (vLLM image): FlashInfer graph-level timing with its own ablations
  (`ws` = zero-copy combine via `payload_in_workspace`, `ws_nosan` = also no sanitize kernel).
- `run_deepep_phase_timeline.sh` (Megatron image): last-layer-only DeepEP timeline with
  `ARGS='--cached'` (cached dispatch), `--num-sms N`, or `--barrier-only` (DeepEP's standalone
  barrier kernel vs an empty kernel).
- `barrier_only_bench.py` (Megatron image, run with `RANK`/`LOCAL_RANK`/`WORLD_SIZE` from Slurm):
  our end barrier vs an empty kernel at several grid sizes; prints the launch floor too.

## 3. Plot

```bash
MPLCONFIGDIR=$TMPDIR/mpl python3 inference-bench/microbench/plot_ep_dispatch_anatomy.py \
    inference-bench/microbench/results/deepep_layers_<tag>.log \
    inference-bench/microbench/results/ours_layers_<tag>.log \
    inference-bench/microbench/results/fi_layers_<tag>.log
# --split: one row each for dispatch and combine (DeepEP and ours only)
```

Runs on a login node (matplotlib only). Writes `results/ep_dispatch_anatomy[_split].png` and prints
each bar's components. Panels are the token counts every backend was measured at. Without
arguments it reads the committed `*_v1/_v2` logs.

## 4. Changing the setup

- **Token counts / layers**: `--tokens`, `--layers` (<= 32 for the timelines), `--max-tokens`
  (buffer sizing; keep it equal across libraries).
- **Model shape**: `HIDDEN`, `EXPERTS`, `TOPK` constants at the top of each script (Ultra:
  2048 / 512 / 22). `ep_dispatch_anatomy.py --model nano` exists for the graph-level bench only.
  DeepEP needs `hidden % 256 == 0`.
- **More GPUs (EP32/64)**: the launchers are single-node (`MASTER_ADDR=127.0.0.1`). For multiple
  nodes set `MASTER_ADDR` to the first node, launch `N x 4` tasks with `--segment N` (NVLS needs
  the nodes in one NVLink domain), and check `deep_ep.get_physical_domain_size` reports one domain.
- **Other library versions**: each patcher asserts every insertion anchor matches exactly once, so
  a new DeepEP / FlashInfer / our-kernel revision fails loudly; update the regexes in `patch()`
  (DeepEP), `patch_source()` (FlashInfer) or `build()` (ours) against the new source.

## 5. Pitfalls already hit (do not rediscover)

- **DeepEP import before NCCL init.** Importing `deep_ep` after `init_process_group` trips its
  duplicate-NCCL check on the NCCL net plugin (`libnccl-net.so`). The scripts import first.
- **Our scratch copy must share the barrier registry.** `ours_layer_timeline.py` replaces the copied
  `barrier.py` with a forwarder to the production module; otherwise `barrier_ptrs` raises KeyError.
- **Do not use nsys CUDA-graph node tracing for durations** of barrier-bound kernels: it inflates
  them 5-8x (per-rank profiler skew lands in every barrier). Use it only for kernel counts.
- **Exit stamps must be the last warp**, not thread 0: epilogue kernels loop over tokens in all
  warps. All timeline tools use a per-warp `atomicMax` at exit.
- **Posted stores**: a dispatch's "barrier" segment includes draining in-flight remote stores; at
  large token counts read barrier + issue together.
- **FlashInfer second wave**: at >= ~152 tokens/GPU its combine (1 CTA/SM) runs in two waves; the
  timeline reports `[combine CTAs starting after a CTA exited]` to confirm.
- **Stale shells**: launchers `cd` to the repo root from their own path, so run the copy in the
  checkout you mean to measure.
