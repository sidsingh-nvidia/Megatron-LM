# agentic-swe: SWE-agent load for inference-bench

Runs mini-swe-agent against an inference server and logs throughput/TPOT to wandb in real time.
Each agent's shell commands run in a remote OpenSandbox sandbox; the agents and all LLM calls
run locally, so every call is timed on the client (start, first token, end, tokens; see below).

## In inference-bench

`CLIENT=swe_ramp` (`server/client.sh`) runs `server/ramp_agents.sh`, which runs this harness at
each agent count in `BENCH` for `RAMP_DURATION`, against the server of the run:

```bash
inference-bench/run.sh inference-bench/configs/disagg/ultrav3_pd_swe.env BENCH="12 25 50" RAMP_DURATION=10m
```

Per level: `<exp dir>/ramp/w<N>/harness.log` and `osb_<job>/shard-*/calls.jsonl` (one record per
LLM call). Needs `OPENSANDBOX_API_KEY` (or `OPEN_SANDBOX_API_KEY`) in the submitting shell.
`RAMP_HARNESS` / `RAMP_PYTHON` override the harness directory and its Python.

## Setup (once)

```bash
cd inference-bench/agentic-swe
uv venv --python 3.13 .venv && uv pip install --python .venv/bin/python -r requirements.txt
```

Without `inference-bench/agentic-swe/.venv`, the scripts fall back to the shared venv in
`/home/sidsingh/opensandbox/.venv`.

## wandb (optional)

Store your wandb key once; without it, wandb logs offline (or set `WANDB_MODE=disabled`):
```bash
echo "export WANDB_API_KEY=<your-key>" > ~/.wandb_credentials && chmod 600 ~/.wandb_credentials
```

A single load level outside inference-bench: `bench_live_opensandbox.sbatch` (see
"Many agents" below).

## Streaming and metrics

Responses are streamed by default; the agent still receives the full response (rebuilt
with `litellm.stream_chunk_builder`). Every call records:

| Metric | Definition |
|---|---|
| E2E latency | request start → end of stream |
| TTFT | request start → first output chunk (reasoning, content or tool call) |
| TPOT | (end of stream − first output chunk) / (output tokens − 1): decode only |
| ITL | gap between successive output chunks (one sample per gap, all calls pooled) |

Each metric is reported as mean / P50 / P90 / P99 / P100 (nearest-rank) for the full run,
per bucket in the end-of-run tables, in the live bucket log lines, and to wandb as
`{mean,p50,p90,p99,p100}_{latency_s,ttft_ms,tpot_ms,itl_ms}`. Streaming requests
`stream_options.include_usage` for token counts, which the server must support (vLLM does).
If the server sends several tokens per chunk, ITL is per chunk, not per token.

`--no-stream` sends plain requests: TTFT and ITL are unavailable and TPOT falls back to
end-to-end latency / output tokens, which includes prefill and queueing.

## Running on OpenSandbox

`bench_live_opensandbox.py` runs `bench_live.py` unchanged, but each task's commands
execute in a remote OpenSandbox sandbox instead of local singularity. The agent loop
and all LLM calls stay in the local process, so metrics are recorded the same way.

```bash
export OPENSANDBOX_DOMAIN=https://<opensandbox-host>
export OPENSANDBOX_API_KEY=<key>
export OPENSANDBOX_INSECURE_SKIP_TLS_VERIFY=true   # self-signed certs only
export OPENAI_API_BASE=http://10.x.x.x:5000/v1 OPENAI_API_KEY=dummy MSWEA_COST_TRACKING=ignore_errors

python bench_live_opensandbox.py --bucket 60 --model openai/nvidia/YourModel \
  --subset verified --split test --workers 16 --slice 0:100 -o runs/osb \
  -c swebench.yaml -c agent.step_limit=100 -c nemotron.yaml
```

Add `--duration T` (seconds, or `90m` / `2h`) for steady-state load: `--workers` agents
run continuously, cycling through the selected tasks (repeats get ids like
`<task>__r2`), until T elapses. Then no new LLM calls start, agents stop with exit
status `DurationReached`, metrics print and the job exits. The first ^C does the same
early. `--grace` (default 300s) bounds how long after T the job may take to exit.

Requires `mini-swe-agent`, `wandb` and the `opensandbox` SDK. Do not pass
`--environment-class`. The OpenSandbox cluster must be able to pull the
`docker.io/swebench/sweb.eval.x86_64.*` images. Each sandbox gets 1 CPU / 8Gi and is
killed when its task ends (server-side TTL of 3h as a backstop).

### Many agents: `--procs` and the sbatch script

One Python process can only run one thread at a time, so past ~10–20 streaming agents
it can't keep up and the client's own queueing shows up as TTFT/TPOT/ITL. `--procs P`
spreads `--workers` over P processes, each with a disjoint share of the tasks, writing
per-call records to `<output>/shard-<i>/calls.jsonl`; the parent merges them for the
live bucket lines, wandb and the final report (per-shard logs: `shard-<i>/console.log`).
Aim for ~10 agents per process.

Run large jobs on a CPU node rather than the login node:

```bash
sbatch --export=ALL,SERVER=10.x.x.x:5000,WORKERS=100,DURATION=10m,\
OPENSANDBOX_DOMAIN=https://<host>,OPENSANDBOX_INSECURE_SKIP_TLS_VERIFY=true \
  bench_live_opensandbox.sbatch
```

`kill`/`scancel` stops all agents and kills their sandboxes; the merged report still prints.

## Outputs

- **wandb**: live `tok_s`, latency/TTFT/TPOT/ITL stats (see above), `cache_hit_pct`, cumulative metrics (wandb entity `WANDB_ENTITY`, default `adlr`)
- **slurm log**: per-call lines + per-bucket summary
- **end-of-run**: full-run stats + bucket table printed to slurm log
